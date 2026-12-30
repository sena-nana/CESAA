"""Equal-area leave-one-scene-out selection experiment on CESAA_CAPTURE frames."""
import argparse
from pathlib import Path

import numpy as np

from evaluate_metrics import composite_over
from quality_study import JITTER, SHAPE, db, load, white, write

SCENES = tuple(f"S{i}" for i in range(1, 7))
BINS = 16
SIZE = 2 * BINS**3
PRIOR = 32


def features(p1, stencil):
    # Input at inference: Pass 1 premultiplied RGBA and the old classification bit.
    # The three continuous axes share a log-like quantizer (16 bins each).
    rgb = np.sqrt(np.maximum(p1[..., :3], 0))
    pad = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    alpha = np.pad(p1[..., 3], 1, mode="edge")
    edge, curve, halo = (np.zeros_like(stencil, dtype="f") for _ in range(3))
    for axis in (0, 1):
        left, right = (np.roll(pad, i, axis=axis)[1:-1, 1:-1] for i in (-1, 1))
        curve = np.maximum(curve, np.max(np.abs(left + right - 2*rgb), axis=-1))
        for i, neighbor in zip((-1, 1), (left, right)):
            edge = np.maximum(edge, np.max(np.abs(neighbor - rgb), axis=-1))
            a = np.roll(alpha, i, axis=axis)[1:-1, 1:-1]
            halo = np.maximum(halo, np.abs(a - p1[..., 3]))

    def quant(x):
        return np.minimum(BINS - 1, np.floor(2*np.log2(1 + 128*x))).astype(np.int32)

    code = stencil.astype(np.int32)
    for x in (edge, curve, halo):
        code = BINS * code + quant(x)
    return code.ravel(), np.maximum(curve, halo).ravel()


def errors(p1, full, ref):
    target = white(ref)
    base = ((p1-target)**2).mean(axis=-1, dtype="d").ravel()
    alt = ((full-target)**2).mean(axis=-1, dtype="d").ravel()
    return base, base-alt


def inputs(folder):
    raw = np.fromfile(folder / "mask.u8", "u1").reshape(SHAPE)
    if not np.isin(raw, [0, 1]).all() or not 0 < raw.sum() < raw.size:
        raise ValueError(f"Invalid stencil in {folder}")
    mask = raw.astype(bool)
    p1 = load(folder, "p1")
    code, edge = features(p1, mask)
    return mask.ravel(), code, edge, white(p1), white(load(folder, "aniso8"))


def fit(folder):
    _, code, _, p1, full = inputs(folder)
    _, gain = errors(p1, full, load(folder, "ref_1024"))
    return np.bincount(code, weights=gain, minlength=SIZE), np.bincount(code, minlength=SIZE)


def top(score, k, priority):
    # Highest scores first. Fixed pseudorandom order inside the last tied bin.
    threshold = np.partition(score, -k)[-k]
    chosen = score > threshold
    tied = np.flatnonzero(score == threshold)
    count = k - int(chosen.sum())
    if count:
        chosen[tied[np.argpartition(priority[tied], count-1)[:count]]] = True
    return chosen


def local_top(score, mask, priority, size=16):
    # Same K in every block as the existing stencil. Tie-break identically to top().
    def blocks(a):
        return a.reshape(SHAPE[0]//size, size, SHAPE[1]//size, size).transpose(0, 2, 1, 3).reshape(-1, size**2)

    budgets = blocks(mask).sum(axis=1)
    order = np.lexsort((blocks(priority), -blocks(score)), axis=1)
    selected = np.zeros_like(order, dtype=bool)
    np.put_along_axis(selected, order, np.arange(size**2) < budgets[:, None], axis=1)
    if not np.array_equal(budgets, selected.sum(axis=1)):
        raise ValueError("Local budget mismatch")
    return selected.reshape(SHAPE[0]//size, SHAPE[1]//size, size, size).transpose(0, 2, 1, 3).ravel()


def policies(mask, code, edge, lut, seed):
    k = int(mask.sum())
    priority = np.random.default_rng(seed).permutation(mask.size)
    scores = lut[code]
    # A bounded exchange controls how many current positives may be displaced.
    old = np.flatnonzero(mask)
    new = np.flatnonzero(~mask)
    limit = min(k//20, len(new))
    bounded = mask.copy()
    if limit:
        out = old[top(-scores[old], limit, priority[old])]
        add = new[top(scores[new], limit, priority[new])]
        out = out[np.argsort(scores[out], kind="stable")]
        add = add[np.argsort(-scores[add], kind="stable")]
        improve = scores[add] > scores[out]
        bounded[out[improve]] = False
        bounded[add[improve]] = True
    return {"baseline": mask, "edge": top(edge, k, priority),
            "local": local_top(edge, mask, priority), "lut": top(scores, k, priority), "bounded": bounded}


def evaluate(folder, lut, rows):
    mask, code, edge, p1, full = inputs(folder)
    k = int(mask.sum())
    # Policies are frozen before loading any held-out reference.
    variants = {seed: policies(mask, code, edge, lut, seed) for seed in (0, 1, 2)}
    refs = ["ref_1024", *JITTER]
    if folder.name == "S6":
        refs.append("ref_4096")
    # Secondary checks on the same selection, with no retraining.
    a, b, r = (load(folder, n) for n in ("p1", "aniso8", "ref_1024"))
    black = [composite_over(x, 0.0) for x in (a, b, r)]
    black_base, black_alt = (
        ((black[0]-black[2])**2).mean(axis=-1, dtype="d").ravel(),
        ((black[1]-black[2])**2).mean(axis=-1, dtype="d").ravel())
    alpha_a, alpha_b = [((x[..., 3]-r[..., 3])**2).ravel() for x in (a, b)]
    extra = {}
    for seed, choices in variants.items():
        for method, sel in choices.items():
            extra[seed, method] = dict(
                black_db_1024=db(np.where(sel, black_alt, black_base).mean()),
                alpha_rmse_1024=1000*np.sqrt(np.where(sel, alpha_b, alpha_a).mean(dtype="d")))
    for ref in refs:
        base, gain = errors(p1, full, load(folder, ref))
        initial = db(np.mean(base - gain*mask))
        oracle = db((base.sum()-np.partition(gain, -k)[-k:].sum()) / gain.size)
        positive = np.maximum(gain, 0)
        for seed, choices in variants.items():
            for method, sel in choices.items():
                if int(sel.sum()) != k:
                    raise ValueError("Selection budget mismatch")
                picked = gain[sel]
                psnr = db((base.sum()-picked.sum())/gain.size)
                if psnr > oracle + 1e-7:
                    raise ValueError("Inconsistent oracle")
                rows.append(dict(scene=folder.name, reference=ref, seed=seed, method=method,
                    **extra[seed, method], selected=k, swaps=int((sel & ~mask).sum()), psnr=psnr,
                    delta_db=psnr-initial, oracle_db=oracle, gap_db=oracle-psnr,
                    negative=int((picked < 0).sum()), negative_pct=100*(picked < 0).mean(),
                    negative_cost=np.maximum(-picked, 0).sum(),
                    missed_positive=int(((gain > 0) & ~sel).sum()),
                    missed_mass_pct=100*positive[~sel].sum()/positive.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stats = {s: fit(args.capture / s) for s in SCENES}
    rows = []
    for case in SCENES:
        total, count = np.sum([stats[s] for s in SCENES if s != case], axis=0)
        lut = total / (count + PRIOR)
        evaluate(args.capture / case, lut, rows)
    write(args.output, "selection_loso", rows)
    summary = []
    for case in SCENES:
        for method in ("baseline", "edge", "local", "lut", "bounded"):
            group = [r for r in rows if r["scene"] == case and r["method"] == method]
            main_rows = [r for r in group if r["reference"] == "ref_1024"]
            sample = [r["delta_db"] for r in group if r["reference"] in JITTER]
            summary.append(dict(scene=case, method=method, selected=group[0]["selected"],
                **{key: np.mean([r[key] for r in main_rows]) for key in
                   ("swaps", "psnr", "black_db_1024", "alpha_rmse_1024", "delta_db", "gap_db", "negative_pct",
                    "negative_cost", "missed_positive", "missed_mass_pct")},
                jitter_min=min(sample), jitter_max=max(sample)))
    write(args.output, "selection_summary", summary)


if __name__ == "__main__":
    main()
