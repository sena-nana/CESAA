"""Analyze D3D12 CESAA_CAPTURE exports with NumPy. All image comparisons are paired."""
import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate_metrics import composite_over

SHAPE = (720, 1280)
FULL = ["aniso8", "aniso16", "aniso0", "ewa0", "ewa1"]
JITTER = [f"jitter_{i}" for i in (17, 29, 43, 71)]


def load(folder, name):
    a = np.fromfile(folder / (name + ".f16"), "<f2").reshape(*SHAPE, 4).astype("f")
    if not np.isfinite(a).all():
        raise ValueError(name)
    return a


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def white(a):
    return composite_over(a, 1.0)


def mse(a, b):
    return np.mean((a - b)**2, dtype=np.float64)


def db(error):
    return -10 * np.log10(max(error, 1e-15))


def boundary(a, ref, mask):
    residual = white(a) - white(ref)
    pairs = np.concatenate([np.diff(residual, axis=i)[np.diff(mask, axis=i)]
                            for i in (0, 1)])
    e = np.abs(pairs).mean(axis=-1) * 1000
    return dict(pairs=len(e), mean=e.mean(), p95=np.percentile(e, 95),
                p99=np.percentile(e, 99), peak=e.max())


def compare(folder, tables):
    name = folder.name
    mask = np.fromfile(folder / "mask.u8", "u1").reshape(SHAPE).astype(bool)
    test = {k: load(folder, k) for k in FULL + ["center_mask", "p1", "cesaa", "rgss"]}
    encoded = {k: white(a) for k, a in test.items()}
    if not np.array_equal(test["p1"][~mask], test["cesaa"][~mask]):
        raise ValueError(f"{name}: Pass 1 changed outside mask")
    ref = load(folder, "ref_1024")
    target = white(ref)
    for key in ["ref_64", "ref_256", "ref_1024"] + JITTER + (["ref_4096"] if name == "S6" else []):
        r = white(load(folder, key))
        results = {k: db(mse(a, r)) for k, a in encoded.items()}
        best = max(FULL, key=results.get)
        tables["convergence"].append(dict(scene=name, reference=key, **results, best=best,
                                          delta=results["cesaa"] - results[best]))
    # Counterfactual splices hold the default stencil fixed. Hardware derivatives
    # may differ under sparse execution, so retain the measured image separately.
    images = {"actual": test["cesaa"], "p1_only": test["p1"]}
    for key in ["p1", "linear_lod", "tent", "zero", "hw", "tri"]:
        images[key + "_fixed"] = np.where(mask[..., None], test["cesaa"], load(folder, key))
    for key in FULL:
        images[key + "_fixed"] = np.where(mask[..., None], test[key], test["p1"])
    for key, a in images.items():
        tables["seams"].append(dict(scene=name, method=key, psnr=db(mse(white(a), target)),
                                    **boundary(a, ref, mask)))
    fg = ref[..., 3] > .01
    hdr = ref[..., :3].max(axis=-1) > 1
    for key, a in test.items():
        tables["linear"].append(dict(scene=name, method=key, hdr_pixels=int(hdr.sum()),
            rgb_rmse=1000*np.sqrt(mse(a[..., :3], ref[..., :3])),
            hdr_rmse=1000*np.sqrt(mse(a[hdr, :3], ref[hdr, :3])) if hdr.any() else ""))
    # Exact expected MSE under a uniform fixed-size subset, and best such subset.
    base = ((encoded["p1"] - target)**2).mean(axis=-1, dtype="d")
    alt = ((encoded["aniso8"] - target)**2).mean(axis=-1, dtype="d")
    gain = base - alt
    n = int(mask.sum())
    best_gain = np.partition(gain.ravel(), -n)[-n:].sum()
    tables["selection"].append(dict(scene=name, selected=n, foreground=int(fg.sum()),
        viewport_pct=100*mask.mean(), foreground_pct=100*mask[fg].mean(),
        pass1=db(base.mean()), full=db(alt.mean()), actual=db(mse(encoded["cesaa"], target)),
        fixed=db(np.where(mask, alt, base).mean()), random=db(base.mean()-mask.mean()*gain.mean()),
        oracle=db(base.mean()-best_gain/mask.size), improved=int((gain[mask] > 0).sum()),
        worsened=int((gain[mask] < 0).sum()), ties=int((gain[mask] == 0).sum()),
        max_active_difference=np.abs(test["cesaa"][mask]-test["aniso8"][mask]).max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path, help="Optional Vulkan M1 and S6 frame root")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {key: [] for key in ["convergence", "selection", "seams", "linear"]}
    for i in range(1, 7):
        compare(args.capture / f"S{i}", tables)
    if args.archive:
        archived = []
        for case in ("S6", "M1"):
            folder = args.archive / case
            ref = load(folder, "ref_64spp")
            mask = np.fromfile(folder / "sparse_mask.u8", "u1").reshape(SHAPE) > 0
            for k in ("cesaa", "msaa_ps_neg1_ewa", "msaa_ps_neg1"):
                a = load(folder, k)
                archived.append(dict(scene=case, method=k, viewport_pct=100*mask.mean(),
                                     foreground_pct=100*mask[ref[..., 3] > .01].mean(),
                                     psnr=db(mse(white(a), white(ref))), **boundary(a, ref, mask)))
        tables["archived_vulkan"] = archived
    for key, rows in tables.items():
        write(args.output, key, rows)


if __name__ == "__main__":
    main()
