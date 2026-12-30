#!/usr/bin/env python3
"""
Standalone Synthetic Benchmark Scene Generator for CESAA (S1-S4 and S3-Stripe).
Released under the MIT License (see ../LICENSE).

Generates the procedural RGBA8 texture atlases (PNG) and deformed triangle
mesh JSON geometry descriptions matching Section 4.1 of the paper:
  - S1: Radial Lineart (1024x1024 16-tap stratified atlas + smooth warp mesh)
  - S2: Aniso Warp (512x512 16-tap checker + 90-cycle stripe atlas + keystone warp)
  - S3: Layered Overlap (512x512 opaque ellipse discs + 8 curved silk ribbons)
  - S3-Stripe: S3 variant with crisp occluded checker pattern behind smooth occluders
  - S4: Mask & Blend (512x512 iris body, clip mask, multiply shadow, HDR additive glow)
"""

import argparse
import json
import math
import os
import numpy as np
from PIL import Image


def linear_to_srgb_u8(rgba_lin):
    rgb = np.clip(rgba_lin[..., :3], 0.0, 1.0)
    srgb = np.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * np.power(np.maximum(rgb, 1e-12), 1.0 / 2.4) - 0.055,
    )
    alpha = np.clip(rgba_lin[..., 3:4], 0.0, 1.0)
    out = np.concatenate([srgb, alpha], axis=-1)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def build_quad_grid_mesh(nx, ny, x0, y0, x1, y1, u0, v0, u1, v1, warp_fn):
    verts = []
    for j in range(ny + 1):
        fy = j / ny
        for i in range(nx + 1):
            fx = i / nx
            bx = x0 + (x1 - x0) * fx
            by = y0 + (y1 - y0) * fy
            bu = u0 + (u1 - u0) * fx
            bv = v0 + (v1 - v0) * fy
            px, py, du, dv = warp_fn(bx, by)
            verts.append({"pos": [float(px), float(py)], "uv": [float(bu + du), float(bv + dv)]})
    indices = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b = a + 1
            c = a + (nx + 1)
            d = c + 1
            indices.extend([a, b, c, b, d, c])
    return verts, indices


def generate_s1_radial_lineart():
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    acc = np.zeros((n, n, 4), dtype=np.float32)
    for sy in range(4):
        for sx in range(4):
            px = xx + (sx + 0.5) * 0.25
            py = yy + (sy + 0.5) * 0.25
            cx = px - 512.0
            cy = py - 512.0
            r = np.hypot(cx, cy)
            theta = np.arctan2(cy, cx)
            spoke = np.abs(np.sin(theta * 12.0)) * r / 12.0
            ring_step = np.mod(r - 120.0, 56.0)
            ring_dist = np.minimum(ring_step, 56.0 - ring_step)
            stroke = np.clip(0.95 - np.minimum(spoke, ring_dist), 0.0, 1.0)
            inner = np.where(r < 485.0, stroke, 0.0)
            acc[..., 0] += 0.02 * inner
            acc[..., 1] += 0.02 * inner
            acc[..., 2] += 0.03 * inner
            acc[..., 3] += inner
    acc *= 1.0 / 16.0
    a = np.maximum(acc[..., 3:4], 1e-5)
    unpremul = np.where(acc[..., 3:4] > 1e-5, np.concatenate([acc[..., :3] / a, acc[..., 3:4]], axis=-1), 0.0)
    verts, idx = build_quad_grid_mesh(
        16, 16, -0.52, -0.82, 0.52, 0.82, 0.02, 0.02, 0.98, 0.98,
        lambda x, y: (x + 0.08 * math.sin(y * 2.5), y + 0.04 * math.cos(x * 3.0), 0.0, 0.0),
    )
    return linear_to_srgb_u8(unpremul), {
        "scene": "s1_radial_lineart",
        "drawables": [{"id": "radial", "order": 0, "blend": "normal", "opacity": 1.0, "vertices": verts, "indices": idx}],
    }


def generate_s2_aniso_warp():
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    acc = np.zeros((n, n, 4), dtype=np.float32)
    for sy in range(4):
        for sx in range(4):
            u = (xx + (sx + 0.5) * 0.25) / n
            v = 1.0 - (yy + (sy + 0.5) * 0.25) / n
            top_mask = v < 0.45
            gx = np.floor(u * 96.0).astype(np.int32)
            gy = np.floor(v * 96.0).astype(np.int32)
            even = ((gx ^ gy) & 1) == 0
            top_rgb = np.where(even[..., None], np.array([0.82, 0.80, 0.76], dtype=np.float32), np.array([0.14, 0.16, 0.22], dtype=np.float32))
            stripe_on = np.sin((u + v) * 90.0 * (2.0 * math.pi)) >= 0.0
            bot_rgb = np.where(stripe_on[..., None], np.array([0.75, 0.72, 0.68], dtype=np.float32), np.array([0.24, 0.22, 0.24], dtype=np.float32))
            rgb = np.where(top_mask[..., None], top_rgb, bot_rgb)
            acc[..., :3] += rgb
            acc[..., 3] += 1.0
    acc *= 1.0 / 16.0
    verts, idx = build_quad_grid_mesh(
        20, 20, 0.0, 0.0, 1.0, 1.0, 0.02, 0.02, 0.98, 0.98,
        lambda fx, fy: (
            (-0.68 * (1.0 - fy) + -0.32 * fy) + ((-0.68 * (1.0 - fy) + -0.32 * fy) * -1.0 + (0.22 * (1.0 - fy) + 0.72 * fy)) * fx + 0.14 * fx * fy,
            0.65 - 1.30 * fy,
            0.0,
            0.0,
        ),
    )
    return linear_to_srgb_u8(acc), {
        "scene": "s2_aniso_warp",
        "drawables": [{"id": "aniso", "order": 0, "blend": "normal", "opacity": 1.0, "vertices": verts, "indices": idx}],
    }


def generate_s3_layered_overlap(stripe_variant=False):
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = (xx + 0.5) / n
    v = 1.0 - (yy + 0.5) / n

    # Upper atlas half: smooth opaque ellipse occluder
    d_ell = np.square((u - 0.5) * n / 140.0) + np.square((v - 0.24) * n / 90.0)
    a_ell = np.clip(0.5 - (np.sqrt(d_ell) - 1.0) * 110.0, 0.0, 1.0)

    # Lower atlas half: translucent Gaussian silk ribbon + subtle dark trim
    edge_x = 0.5 - np.abs(u - 0.5)
    ink = (np.abs(0.032 - edge_x) * n) < 1.4
    end_fade = np.clip(1.0 - np.power(np.abs(v - 0.74) / 0.24, 2.2), 0.0, 1.0)
    body_cov = np.clip((edge_x - 0.025) * n, 0.0, 1.0) * end_fade
    ink_mask = ink & (u < 0.5) & (end_fade > 0.05)

    low_r = np.where(ink_mask, 0.10, 0.92)
    low_g = np.where(ink_mask, 0.04, 0.46)
    low_b = np.where(ink_mask, 0.05, 0.50)
    low_a = np.where(ink_mask, end_fade, 0.78 * body_cov)

    top_half = v < 0.48
    img = np.stack([
        np.where(top_half, 0.55, low_r),
        np.where(top_half, 0.44, low_g),
        np.where(top_half, 0.36, low_b),
        np.where(top_half, a_ell, low_a),
    ], axis=-1)

    drawables = []
    if stripe_variant:
        d_ell = np.square((u - 0.5) * n / 140.0) + np.square((v - 0.24) * n / 90.0)
        a_ell_s = np.clip(0.5 - (np.sqrt(d_ell) - 1.0) * 110.0, 0.0, 1.0)
        stripe = np.sin((u + v) * 32.0) > 0.0
        st_r = np.where(stripe, 0.14, 0.86)
        st_g = np.where(stripe, 0.12, 0.78)
        st_b = np.where(stripe, 0.22, 0.66)
        img = np.stack([
            np.where(top_half, st_r, low_r),
            np.where(top_half, st_g, low_g),
            np.where(top_half, st_b, low_b),
            np.where(top_half, a_ell_s, low_a),
        ], axis=-1)

    for k in range(3):
        cx = (k - 1.0) * 0.16
        ov, oi = build_quad_grid_mesh(8, 8, cx - 0.24, -0.36, cx + 0.24, 0.22, 0.15, 0.02, 0.85, 0.46, lambda x, y: (x, y, 0.0, 0.0))
        drawables.append({"id": f"occ_{k}", "order": k, "blend": "normal", "opacity": 1.0, "vertices": ov, "indices": oi})

    for r in range(8):
        ang = -0.75 + r * 0.21
        ca, sa = math.cos(ang), math.sin(ang)

        def rib_warp(x, y, a=ang, c=ca, s=sa):
            bend = 0.18 * math.sin(y * 2.2) + a * 0.45 * (y + 0.3)
            rx = (x + bend) * c - y * s * 0.22
            ry = (x + bend) * s * 0.22 + y * c
            return rx * 0.78, ry * 0.85, 0.0, 0.0

        rv, ri = build_quad_grid_mesh(12, 16, -0.09, -0.68, 0.09, 0.62, 0.38, 0.50, 0.62, 0.98, rib_warp)
        drawables.append({"id": f"rib_{r}", "order": 10 + r, "blend": "normal", "opacity": 1.0, "vertices": rv, "indices": ri})

    name = "s3_stripe_overlap" if stripe_variant else "s3_layered_overlap"
    return linear_to_srgb_u8(img), {"scene": name, "drawables": drawables}


def generate_s4_mask_and_blend():
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = (xx + 0.5) / n
    v = 1.0 - (yy + 0.5) / n
    dx = (u - 0.5) * 2.0
    dy = (v - 0.5) * 2.0
    r = np.hypot(dx, dy)

    q_tl = (v < 0.5) & (u < 0.5)
    q_tr = (v < 0.5) & (u >= 0.5)

    d_tl = np.hypot((u - 0.25) * 4.0, (v - 0.25) * 4.0)
    a_tl = np.clip((0.85 - d_tl) * 60.0, 0.0, 1.0)

    d_tr = np.hypot((u - 0.75) * 4.0, (v - 0.25) * 4.0)
    a_tr = np.clip((0.09 - np.abs(d_tr - 0.58)) * 60.0, 0.0, 1.0)

    base_a = np.clip((0.90 - r) * 60.0, 0.0, 1.0)
    ring_c = np.where((r > 0.35) & (r < 0.43), 0.15, 0.82)

    img_r = np.where(q_tl, 1.0, np.where(q_tr, 1.0, 0.95 * ring_c))
    img_g = np.where(q_tl, 1.0, np.where(q_tr, 0.88, 0.75 * ring_c))
    img_b = np.where(q_tl, 1.0, np.where(q_tr, 0.45, 0.32))
    img_a = np.where(q_tl, a_tl, np.where(q_tr, a_tr, base_a))
    img = np.stack([img_r, img_g, img_b, img_a], axis=-1)

    mv, mi = build_quad_grid_mesh(8, 8, -0.40, -0.58, 0.40, 0.58, 0.02, 0.02, 0.48, 0.48, lambda x, y: (x, y, 0.0, 0.0))
    bv, bi = build_quad_grid_mesh(8, 8, -0.45, -0.62, 0.45, 0.62, 0.05, 0.52, 0.95, 0.98, lambda x, y: (x, y, 0.0, 0.0))
    shv, shi = build_quad_grid_mesh(8, 8, -0.40, -0.35, 0.40, 0.55, 0.05, 0.52, 0.95, 0.98, lambda x, y: (x, y, 0.0, 0.0))
    gv, gi = build_quad_grid_mesh(8, 8, -0.42, -0.55, 0.42, 0.55, 0.52, 0.02, 0.98, 0.48, lambda x, y: (x + 0.04, y + 0.06, 0.0, 0.0))

    return linear_to_srgb_u8(img), {
        "scene": "s4_mask_and_blend",
        "drawables": [
            {"id": "mask_iris", "order": 0, "blend": "normal", "opacity": 1.0, "vertices": mv, "indices": mi},
            {"id": "iris_body", "order": 1, "blend": "normal", "opacity": 1.0, "clip": ["mask_iris"], "vertices": bv, "indices": bi},
            {"id": "iris_shadow", "order": 2, "blend": "multiply", "opacity": 0.45, "clip": ["mask_iris"], "vertices": shv, "indices": shi},
            {"id": "hdr_glow", "order": 3, "blend": "additive", "opacity": 0.85, "clip": ["mask_iris"], "vertices": gv, "indices": gi},
        ],
    }


def generate_s5_clockwork_botanical():
    n = 2048
    half = n // 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = (xx + 0.5) / n
    v = 1.0 - (yy + 0.5) / n

    q0 = (u < 0.5) & (v >= 0.5)
    q1 = (u >= 0.5) & (v >= 0.5)
    q2 = (u < 0.5) & (v < 0.5)

    # Q0: Brass clockwork gear
    lu0 = (u * 2.0 - 0.5) * 2.0
    lv0 = ((v - 0.5) * 2.0 - 0.5) * 2.0
    r0 = np.hypot(lu0, lv0)
    ang0 = np.arctan2(lv0, lu0)
    teeth = 0.065 * np.clip(np.cos(32.0 * ang0), -1.0, 1.0)
    outer = 0.80 + teeth
    inner = 0.34
    cov_out = np.clip((outer - r0) * half * 0.42, 0.0, 1.0)
    cov_in = np.clip((r0 - inner) * half * 0.42, 0.0, 1.0)
    hole = np.clip((np.abs(r0 - 0.56) - 0.07) * half * 0.42, 0.0, 1.0)
    spoke = np.clip(np.abs(np.sin(4.0 * ang0)) * r0 * half * 0.35 - 6.0, 0.0, 1.0)
    cov0 = cov_out * cov_in * np.maximum(hole, spoke)
    edge_dist = np.minimum(np.abs(r0 - outer), np.abs(r0 - inner))
    ink0 = np.clip(1.0 - (edge_dist * half * 0.45 / 1.4), 0.0, 1.0)
    hatch = np.where(np.sin((u + v) * 220.0) > 0.55, 0.38, 0.86)
    q0_r = hatch * (1.0 - 0.88 * ink0)
    q0_g = hatch * 0.78 * (1.0 - 0.88 * ink0)
    q0_b = hatch * 0.42 * (1.0 - 0.88 * ink0)
    q0_a = np.maximum(cov0, ink0 * cov_out * cov_in)

    # Q1: Botanical petal + ink border + veins
    lu1 = ((u - 0.5) * 2.0 - 0.5) * 2.0
    lv1 = ((v - 0.5) * 2.0 - 0.5) * 2.0
    width_env = np.sqrt(np.maximum(1.0 - lv1 * lv1, 0.0)) * 0.52
    sd_px = (width_env - np.abs(lu1)) * half * 0.45
    cov1 = np.clip(sd_px + 0.5, 0.0, 1.0)
    ink1 = np.clip(1.0 - np.abs(sd_px - 0.5) / 1.35, 0.0, 1.0)
    vein = np.maximum(
        np.clip(1.0 - (np.abs(lu1) * half * 0.45 - 0.2) / 1.1, 0.0, 1.0),
        np.clip(1.0 - np.abs(np.mod((lv1 - 0.65 * np.abs(lu1)) * 14.0, 1.0) - 0.5) * 14.0, 0.0, 1.0) * 0.45,
    )
    t_shade = np.clip(0.5 * (lv1 + 1.0), 0.0, 1.0)
    base_r = 0.88 - 0.34 * t_shade
    base_g = 0.28 + 0.35 * (1.0 - t_shade)
    base_b = 0.46 + 0.25 * (1.0 - t_shade)
    ink_k = np.maximum(ink1, vein * 0.65)
    q1_r = base_r * (1.0 - 0.88 * ink_k)
    q1_g = base_g * (1.0 - 0.88 * ink_k)
    q1_b = base_b * (1.0 - 0.88 * ink_k)

    # Q2: Smooth opaque jewel center badge + gold bezel rim
    lu2 = (u * 2.0 - 0.5) * 2.0
    lv2 = (v * 2.0 - 0.5) * 2.0
    r2 = np.hypot(lu2, lv2)
    cov2 = np.clip((0.75 - r2) * half * 0.45, 0.0, 1.0)
    rim2 = (np.abs(r2 - 0.64) * half * 0.45 / 2.2) < 1.0
    grad2 = np.clip(0.25 + 0.45 * (1.0 - r2), 0.0, 1.0)
    q2_r = np.where(rim2, 0.96, 0.18 * grad2)
    q2_g = np.where(rim2, 0.84, 0.48 * grad2)
    q2_b = np.where(rim2, 0.38, 0.78 * grad2)

    # Q3: Rosette clip mask
    lu3 = ((u - 0.5) * 2.0 - 0.5) * 2.0
    lv3 = (v * 2.0 - 0.5) * 2.0
    r3 = np.hypot(lu3, lv3)
    ang3 = np.arctan2(lv3, lu3)
    bound3 = 0.72 + 0.10 * np.cos(6.0 * ang3)
    cov3 = np.clip((bound3 - r3) * half * 0.45, 0.0, 1.0)

    img = np.stack([
        np.where(q0, q0_r, np.where(q1, q1_r, np.where(q2, q2_r, 1.0))),
        np.where(q0, q0_g, np.where(q1, q1_g, np.where(q2, q2_g, 1.0))),
        np.where(q0, q0_b, np.where(q1, q1_b, np.where(q2, q2_b, 1.0))),
        np.where(q0, q0_a, np.where(q1, cov1, np.where(q2, cov2, cov3))),
    ], axis=-1).astype(np.float32)

    drawables = []
    # 1. Background warped gear
    v_bg, i_bg = build_quad_grid_mesh(
        16, 16, -0.78, -0.82, 0.78, 0.82, 0.02, 0.52, 0.48, 0.98,
        lambda x, y: (x * 0.88 + (0.14 * y + 0.08 * math.sin(x * 2.4)) * 0.35, y * 0.88, 0.0, 0.0),
    )
    drawables.append({"id": "gear_bg", "order": 0, "blend": "normal", "opacity": 0.95, "vertices": v_bg, "indices": i_bg})

    # 2. Three secondary gears
    for g, (gx, gy, gs, ga) in enumerate([(-0.42, 0.36, 0.46, 0.25), (0.44, -0.34, 0.48, -0.35), (0.42, 0.38, 0.36, 0.65)]):
        ca, sa = math.cos(ga), math.sin(ga)
        vg, ig = build_quad_grid_mesh(
            16, 16, -gs, -gs, gs, gs, 0.02, 0.52, 0.48, 0.98,
            lambda x, y, c=ca, s=sa, ox=gx, oy=gy: (x * c - y * s + ox, x * s + y * c + oy, 0.0, 0.0),
        )
        drawables.append({"id": f"gear_{g}", "order": 1 + g, "blend": "normal", "opacity": 1.0, "vertices": vg, "indices": ig})

    # 3. Three rosette clip masks
    for m in range(3):
        off = (m - 1.0) * 0.22
        vm, im = build_quad_grid_mesh(8, 8, -0.58 + off, -0.58, 0.58 + off, 0.58, 0.52, 0.02, 0.98, 0.48, lambda x, y: (x, y, 0.0, 0.0))
        drawables.append({"id": f"mask_{m}", "order": 10 + m, "blend": "normal", "opacity": 1.0, "vertices": vm, "indices": im})

    # 4. 72 warped botanical petals across 3 concentric rings
    order = 20
    for ring in range(3):
        count = 24
        rad = 0.28 + 0.20 * ring
        plen = 0.26 + 0.07 * ring
        pwid = 0.12 + 0.02 * ring
        for k in range(count):
            a = (k / count) * 2.0 * math.pi + 0.13 * ring
            ca, sa = math.cos(a), math.sin(a)
            cx = ca * rad
            cy = sa * rad * 1.15
            vp, ip = build_quad_grid_mesh(
                8, 8, -pwid, -plen, pwid, plen, 0.52, 0.52, 0.98, 0.98,
                lambda x, y, c=ca, s=sa, ox=cx, oy=cy: (
                    (x + 0.04 * math.sin(y * 3.0)) * c - y * s + ox,
                    (x + 0.04 * math.sin(y * 3.0)) * s + y * c + oy,
                    0.0, 0.0,
                ),
            )
            entry = {"id": f"petal_{ring}_{k}", "order": order, "vertices": vp, "indices": ip}
            if k % 5 == 0:
                entry["clip"] = [f"mask_{ring % 3}"]
            if ring == 2 and k % 6 == 0:
                entry["blend"] = "additive"
                entry["opacity"] = 0.65
                entry["blend_color"] = [1.45, 1.15, 0.65]
            elif k % 4 == 1:
                entry["blend"] = "multiply"
                entry["opacity"] = 0.82
            else:
                entry["blend"] = "normal"
                entry["opacity"] = 0.94
            drawables.append(entry)
            order += 1

    # 5. 6 smooth opaque central jewel badges
    for b in range(6):
        ang = (b / 6.0) * 2.0 * math.pi
        cx = 0.0 if b == 0 else 0.34 * math.cos(ang)
        cy = 0.0 if b == 0 else 0.34 * math.sin(ang)
        sz = 0.22 if b == 0 else 0.11
        vb, ib = build_quad_grid_mesh(8, 8, cx - sz, cy - sz, cx + sz, cy + sz, 0.02, 0.02, 0.48, 0.48, lambda x, y: (x, y, 0.0, 0.0))
        drawables.append({"id": f"badge_{b}", "order": order + b, "blend": "normal", "opacity": 1.0, "vertices": vb, "indices": ib})

    return linear_to_srgb_u8(img), {"scene": "s5_clockwork_botanical", "drawables": drawables}


def _make_poly_emblem_py(cx, cy, rx, ry, tilt, lobes, amp, u0, v0, u1, v1):
    segs, rings = 48, 6
    verts = []
    inds = []
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    ru, rv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
    verts.append({"pos": [float(cx), float(cy)], "uv": [float(cu), float(cv)]})
    ct, st = math.cos(tilt), math.sin(tilt)
    for ri in range(1, rings + 1):
        rr = ri / rings
        for si in range(segs):
            th = (si / segs) * 2.0 * math.pi
            mod_r = rr * (1.0 + amp * math.cos(lobes * th))
            lx = mod_r * math.cos(th)
            ly = mod_r * math.sin(th)
            px_x = lx * rx * 1280.0
            px_y = ly * ry * 720.0
            wx = (px_x * ct - px_y * st) / 1280.0 + cx
            wy = (px_x * st + px_y * ct) / 720.0 + cy
            u = cu + ru * lx / (1.0 + amp)
            v = cv + rv * ly / (1.0 + amp)
            verts.append({"pos": [float(wx), float(wy)], "uv": [float(u), float(v)]})
    for si in range(segs):
        s1 = (si + 1) % segs
        inds.extend([0, 1 + si, 1 + s1])
    for ri in range(1, rings):
        r0 = 1 + (ri - 1) * segs
        r1 = 1 + ri * segs
        for si in range(segs):
            s1 = (si + 1) % segs
            a, b = r0 + si, r0 + s1
            c, d = r1 + si, r1 + s1
            inds.extend([a, b, c, b, d, c])
    return verts, inds


def generate_s6_minified_cel_emblem():
    n = 2048
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = (xx + 0.5) / n
    v = 1.0 - (yy + 0.5) / n

    # Q_main: Dark charcoal-indigo cel cloak + smooth interior seam contours
    lx_m = (u / 0.75 - 0.5) * 2.0
    ly_m = ((v - 0.25) / 0.75 - 0.5) * 2.0
    r_m = np.hypot(lx_m, ly_m)
    ang_m = np.arctan2(ly_m, lx_m)
    shade_sd = (ly_m + 0.22 * lx_m + 0.08 * np.sin(2.0 * ang_m) - 0.06) * 768.0
    cel_t = np.clip(shade_sd / 20.0 + 0.5, 0.0, 1.0)
    grad_m = np.clip(0.5 + 0.5 * (0.6 * lx_m - 0.8 * ly_m), 0.0, 1.0)
    base_r = np.clip((0.03 + 0.05 * grad_m) * (1.0 - 0.35 * cel_t), 0.015, 0.96)
    base_g = np.clip((0.05 + 0.06 * grad_m) * (1.0 - 0.30 * cel_t), 0.02, 0.96)
    base_b = np.clip((0.11 + 0.08 * grad_m) * (1.0 - 0.20 * cel_t), 0.04, 0.96)
    ring1_d = np.abs(r_m - (0.68 + 0.03 * np.cos(6.0 * ang_m))) * 768.0
    ring2_d = np.abs(r_m - (0.42 + 0.02 * np.sin(4.0 * ang_m))) * 768.0
    fold_d = np.abs(lx_m * 0.72 + ly_m * 0.36 - 0.12 * np.sin(ly_m * 4.0)) * 768.0
    ink = np.clip(1.0 - np.maximum(np.minimum(np.minimum(ring1_d, ring2_d), fold_d) - 4.2, 0.0) / 3.0, 0.0, 1.0)
    qm_r = base_r * (1.0 - 0.32 * ink) + 0.12 * ink
    qm_g = base_g * (1.0 - 0.32 * ink) + 0.16 * ink
    qm_b = base_b * (1.0 - 0.24 * ink) + 0.26 * ink

    # Jewel badge tile
    lx_j = ((u - 0.25) / 0.50 - 0.5) * 4.0
    ly_j = (v / 0.25 - 0.5) * 2.0
    r_j = np.hypot(lx_j, ly_j)
    rim_j = np.clip(1.0 - np.maximum(np.abs(r_j - 0.68) * 256.0 - 5.0, 0.0) / 2.4, 0.0, 1.0)
    g_j = np.clip(0.38 + 0.54 * (1.0 - r_j * 0.75), 0.0, 1.0)
    qj_r = (0.24 * g_j) * (1.0 - rim_j) + 0.96 * rim_j
    qj_g = (0.54 * g_j) * (1.0 - rim_j) + 0.84 * rim_j
    qj_b = (0.90 * g_j) * (1.0 - rim_j) + 0.36 * rim_j

    # Q4 right column regions
    lx_r = ((u - 0.75) / 0.25 - 0.5) * 2.0
    ly_r_top = ((v - 0.75) / 0.25 - 0.5) * 2.0
    g_rt = np.clip(0.5 + 0.5 * ly_r_top, 0.0, 1.0)
    rim_hi = np.clip(1.0 - np.maximum(np.abs(np.abs(lx_r) - 0.85) * 256.0 - 3.0, 0.0) / 2.0, 0.0, 1.0)
    qsash_r = 0.18 + 0.12 * g_rt - 0.04 * rim_hi
    qsash_g = 0.04 + 0.04 * g_rt
    qsash_b = 0.09 + 0.07 * g_rt

    ly_r_mid = ((v - 0.50) / 0.25 - 0.5) * 2.0
    g_rm = np.clip(0.5 + 0.5 * ly_r_mid, 0.0, 1.0)
    edge_hi = np.clip(1.0 - np.maximum(np.abs(np.abs(lx_r) - 0.85) * 256.0 - 3.0, 0.0) / 2.0, 0.0, 1.0)
    qsh_r = 0.28 + 0.12 * g_rm - 0.06 * edge_hi
    qsh_g = 0.34 + 0.14 * g_rm - 0.06 * edge_hi
    qsh_b = 0.64 + 0.10 * g_rm

    ly_r_bot = (v / 0.50 - 0.5) * 2.0
    g_rb = np.clip(0.5 + 0.5 * ly_r_bot, 0.0, 1.0)
    c_hi = np.clip(1.0 - lx_r * lx_r * 0.45, 0.5, 1.0)
    qrib_r = np.clip((0.95 - 0.12 * g_rb) * c_hi, 0.1, 0.98)
    qrib_g = np.clip((0.86 - 0.14 * g_rb) * c_hi, 0.1, 0.98)
    qrib_b = np.clip((0.76 - 0.04 * g_rb) * c_hi, 0.1, 0.98)

    m_main = (u < 0.75) & (v >= 0.25)
    m_mask = (u < 0.25) & (v < 0.25)
    m_jewel = (u >= 0.25) & (u < 0.75) & (v < 0.25)
    m_sash = (u >= 0.75) & (v >= 0.75)
    m_shad = (u >= 0.75) & (v >= 0.50) & (v < 0.75)

    out_r = np.where(m_main, qm_r, np.where(m_mask, 0.96, np.where(m_jewel, qj_r, np.where(m_sash, qsash_r, np.where(m_shad, qsh_r, qrib_r)))))
    out_g = np.where(m_main, qm_g, np.where(m_mask, 0.94, np.where(m_jewel, qj_g, np.where(m_sash, qsash_g, np.where(m_shad, qsh_g, qrib_g)))))
    out_b = np.where(m_main, qm_b, np.where(m_mask, 0.90, np.where(m_jewel, qj_b, np.where(m_sash, qsash_b, np.where(m_shad, qsh_b, qrib_b)))))
    img = np.stack([out_r, out_g, out_b, np.ones_like(out_r)], axis=-1).astype(np.float32)

    drawables = []
    panels = [
        ("cloak_back", 0.00, 0.10, 0.21, 0.373, 0.0, 1.0),
        ("cape_left", -0.18, -0.02, 0.19, 0.338, 0.16, 1.0),
        ("cape_right", 0.18, -0.02, 0.19, 0.338, -0.16, 1.0),
        ("skirt_left", -0.13, -0.34, 0.19, 0.338, -0.12, 0.96),
        ("skirt_right", 0.13, -0.34, 0.19, 0.338, 0.12, 0.96),
    ]
    for idx, (nm, ox, oy, hw, hh, tilt, op) in enumerate(panels):
        vtx, idx_l = _make_poly_emblem_py(ox, oy, hw, hh, tilt, 6.0, 0.08, 0.02, 0.27, 0.73, 0.98)
        drawables.append({"id": nm, "order": idx, "blend": "normal", "opacity": op, "vertices": vtx, "indices": idx_l})

    for ridx in range(24):
        cx = (ridx - 11.5) * 0.028
        cy = 0.02 + ((ridx % 4) - 1.5) * 0.10
        ang = (ridx - 11.5) * 0.10
        ca, sa = math.cos(ang), math.sin(ang)
        length = 0.40
        base_w = 0.018
        steps = 24
        vtx = []
        idx_l = []
        for si in range(steps + 1):
            t = si / steps
            sy = (t - 0.5) * 2.0 * length
            curve_x = 0.045 * math.sin(t * 5.0 + ridx * 0.7)
            w_t = max(base_w * (1.0 - 0.50 * abs(t - 0.5) * 2.0), base_w * 0.45)
            v_uv = 0.02 + 0.46 * t
            for side, u_uv in ((-1.0, 0.77), (1.0, 0.98)):
                lx = (curve_x + side * w_t) * 1280.0
                ly = sy * 720.0
                rx = (lx * ca - ly * sa) / 1280.0 + cx
                ry = (lx * sa + ly * ca) / 720.0 + cy
                vtx.append({"pos": [float(rx), float(ry)], "uv": [float(u_uv), float(v_uv)]})
            if si < steps:
                b = si * 2
                idx_l.extend([b, b + 1, b + 2, b + 1, b + 3, b + 2])
        drawables.append({"id": f"ribbon_{ridx}", "order": 6 + ridx, "blend": "normal", "opacity": 1.0, "vertices": vtx, "indices": idx_l})

    for mask_nm, sash_nm, sh_nm, wx, order_base in [
        ("mask_wing_l", "wing_sash_l", "wing_shadow_l", -0.18, 30),
        ("mask_wing_r", "wing_sash_r", "wing_shadow_r", 0.18, 33),
    ]:
        mv, mi = _make_poly_emblem_py(wx, 0.02, 0.11, 0.195, 0.15, 5.0, 0.22, 0.02, 0.02, 0.23, 0.23)
        drawables.append({"id": mask_nm, "order": order_base, "blend": "normal", "opacity": 1.0, "vertices": mv, "indices": mi})
        sv, si = _make_poly_emblem_py(wx, 0.02, 0.10, 0.178, -0.15, 4.0, 0.18, 0.77, 0.77, 0.98, 0.98)
        drawables.append({"id": sash_nm, "order": order_base + 1, "blend": "normal", "opacity": 0.95, "clip": [mask_nm], "vertices": sv, "indices": si})
        hv, hi = build_quad_grid_mesh(6, 6, wx - 0.11, 0.02 - 0.195, wx + 0.11, 0.02 + 0.195, 0.77, 0.52, 0.98, 0.73, lambda x, y: (x, y, 0.0, 0.0))
        drawables.append({"id": sh_nm, "order": order_base + 2, "blend": "multiply", "opacity": 0.72, "clip": [mask_nm], "vertices": hv, "indices": hi})

    mv, mi = _make_poly_emblem_py(0.0, 0.0, 0.16, 0.284, 0.0, 5.0, 0.22, 0.02, 0.02, 0.23, 0.23)
    drawables.append({"id": "mask_emblem", "order": 40, "blend": "normal", "opacity": 1.0, "vertices": mv, "indices": mi})
    hv, hi = build_quad_grid_mesh(8, 8, -0.18, -0.32, 0.15, 0.25, 0.77, 0.52, 0.98, 0.73, lambda x, y: (x - 0.02, y - 0.03, 0.0, 0.0))
    drawables.append({"id": "cel_shadow", "order": 41, "blend": "multiply", "opacity": 0.75, "clip": ["mask_emblem"], "vertices": hv, "indices": hi})
    sv, si = _make_poly_emblem_py(0.0, 0.0, 0.145, 0.258, 0.25, 4.0, 0.15, 0.77, 0.77, 0.98, 0.98)
    drawables.append({"id": "clipped_sash", "order": 42, "blend": "normal", "opacity": 0.95, "clip": ["mask_emblem"], "vertices": sv, "indices": si})
    av, ai = build_quad_grid_mesh(8, 8, -0.11, -0.195, 0.11, 0.195, 0.77, 0.04, 0.98, 0.46, lambda x, y: (x + 0.02, y + 0.04, 0.0, 0.0))
    drawables.append({"id": "hdr_catchlight", "order": 43, "blend": "additive", "opacity": 0.22, "clip": ["mask_emblem"], "vertices": av, "indices": ai})
    jv, ji = _make_poly_emblem_py(0.0, 0.0, 0.075, 0.133, 0.0, 1.0, 0.0, 0.385, 0.01, 0.615, 0.24)
    drawables.append({"id": "center_badge", "order": 45, "blend": "normal", "opacity": 1.0, "vertices": jv, "indices": ji})

    return linear_to_srgb_u8(img), {"scene": "s6_minified_cel_emblem", "blend_space": "gamma", "drawables": drawables}


def main():
    parser = argparse.ArgumentParser(description="Generate canonical S1-S6 synthetic CESAA scenes.")
    parser.add_argument("--out-dir", default="./generated_scenes", help="Output directory for atlas PNGs and scene JSON.")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    builders = [
        ("s1_radial_lineart", generate_s1_radial_lineart),
        ("s2_aniso_warp", generate_s2_aniso_warp),
        ("s3_layered_overlap", lambda: generate_s3_layered_overlap(False)),
        ("s3_stripe_overlap", lambda: generate_s3_layered_overlap(True)),
        ("s4_mask_and_blend", generate_s4_mask_and_blend),
        ("s5_clockwork_botanical", generate_s5_clockwork_botanical),
        ("s6_minified_cel_emblem", generate_s6_minified_cel_emblem),
    ]
    for name, fn in builders:
        rgba_u8, meta = fn()
        tex_path = os.path.join(args.out_dir, f"{name}_atlas.png")
        json_path = os.path.join(args.out_dir, f"{name}.json")
        Image.fromarray(rgba_u8, mode="RGBA").save(tex_path)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"Generated {name}: atlas={rgba_u8.shape} -> {tex_path}")


if __name__ == "__main__":
    main()
