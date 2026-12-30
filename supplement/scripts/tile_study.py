"""Validate measured D3D12 tile replay and aggregate paired GPU timestamps."""
import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate_metrics import composite_over
from quality_study import JITTER, SHAPE, boundary, db, load, mse, white, write
from selection_study import SCENES, features, local_top


def mask(folder, name):
    raw = np.fromfile(folder / (name + ".u8"), "u1").reshape(SHAPE)
    if not np.isin(raw, [0, 1]).all():
        raise ValueError(folder)
    return raw.astype(bool)


def times(folder, raw):
    with (folder / "tile_times.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 80:
        raise ValueError(folder)
    result = {}
    for index, row in enumerate(rows):
        label = "tile" if index % 4 in (1, 2) else "baseline"
        if int(row["pair"]) != index//2 or row["method"] != label:
            raise ValueError(row)
        raw.append(dict(scene=folder.name, **row))
    for label in ("baseline", "tile"):
        group = [r for r in rows if r["method"] == label]
        for key in ("total_ms", "classify_ms", "dispatch_ms"):
            x = np.array([float(r[key]) for r in group])
            if not np.isfinite(x).all() or np.any(x < 0):
                raise ValueError(folder)
            result[label+"_"+key] = np.median(x)
            if key == "total_ms":
                result[label+"_p95_ms"] = np.percentile(x, 95)
    paired = [float(r["total_ms"]) * (1 if r["method"] == "tile" else -1) for r in rows]
    result["paired_delta_ms"] = np.median(np.reshape(paired, (-1, 2)).sum(axis=1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results, raw, sweep, motion, previous = [], [], [], [], {}
    for scene in (*SCENES, *(f"S6_f{i}" for i in range(1, 8))):
        folder = args.capture / scene
        old, new = mask(folder, "mask"), mask(folder, "tile")
        p1, full, ref = (load(folder, n) for n in ("p1", "aniso8", "ref_1024"))
        _, score = features(p1, old)
        priority = np.arange(old.size)

        def predict(bonus):
            rank = np.rint(1024*score) + bonus*old.ravel()
            return local_top(rank, old.ravel(), priority).reshape(SHAPE)

        def tiles(a):
            return a.reshape(45, 16, 80, 16).sum(axis=(1, 3))

        if not np.array_equal(tiles(old), tiles(new)):
            raise ValueError(f"{scene} tile budget mismatch")
        row = dict(scene=scene, k=int(old.sum()), swaps=int((new & ~old).sum()),
                   mask_diff=int((predict(64) != new).sum()), **times(folder, raw))
        a, b, target = map(white, (p1, full, ref))
        e0, e1 = [np.mean((x-target)**2, axis=-1, dtype="d") for x in (a, b)]
        gain = e0-e1
        oracle = db((e0.sum()-np.partition(gain.ravel(), -row["k"])[-row["k"]:].sum())/old.size)
        if scene in SCENES:
            for bonus in (0, 32, 64, 128, 256, 512, 768, 1024):
                sweep.append(dict(scene=scene, bonus=bonus,
                                  delta_db=db(np.where(predict(bonus), e1, e0).mean())
                                  - db(np.where(old, e1, e0).mean())))
        base, tile = load(folder, "cesaa"), load(folder, "tile")
        for label, img, sel in (("baseline", base, old), ("tile", tile, new)):
            pred = np.where(sel, e1, e0)
            residual = white(img)-target
            metrics = dict(psnr=db(mse(white(img), target)),
                           black=db(mse(composite_over(img, 0), composite_over(ref, 0))),
                           alpha=1000*np.sqrt(mse(img[..., 3], ref[..., 3])),
                           linear=1000*np.sqrt(mse(img[..., :3], ref[..., :3])),
                           seam_p95=boundary(img, ref, sel)["p95"],
                           predicted=db(pred.mean()), predicted_gap=oracle-db(pred.mean()),
                           negative_cost=-gain[sel & (gain < 0)].sum(),
                           missed_pct=100*gain[~sel & (gain > 0)].sum()/gain[gain > 0].sum())
            row.update({label+"_"+k: v for k, v in metrics.items()})
            if scene.startswith("S6"):
                if label in previous:
                    motion.append(dict(scene=scene, method=label,
                                       residual_step=1000*np.sqrt(mse(residual, previous[label]))))
                previous[label] = residual
        row["delta_db"] = row["tile_psnr"]-row["baseline_psnr"]
        if scene in SCENES:
            def delta(name):
                r = white(load(folder, name))
                return db(mse(white(tile), r))-db(mse(white(base), r))
            values = [delta(n) for n in JITTER]
            row.update(jitter_min=min(values), jitter_max=max(values))
            if scene == "S6":
                row["delta_4096"] = delta("ref_4096")
        results.append(row)
    for row in results:
        for key in ("jitter_min", "jitter_max", "delta_4096"):
            row.setdefault(key, "")
    for name, data in (("tile_summary", results), ("tile_samples", raw),
                       ("tile_sweep", sweep), ("tile_motion", motion)):
        write(args.output, name, data)


if __name__ == "__main__":
    main()
