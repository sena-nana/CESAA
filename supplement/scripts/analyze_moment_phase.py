"""Score the frozen phase-moment ablation captures without changing their mask."""
import argparse
from pathlib import Path
import numpy as np
from quality_study import load, composite_over, mse, db, write

METHODS = ['moment_exact', 'moment_lod_only', 'moment_residual_only', 'moment_both']


def analyze(root):
    rows = []
    for i in range(1, 7):
        folder = root / f'S{i}'
        mask = np.fromfile(folder / 'mask.u8', 'u1').reshape(720, 1280)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError('non-binary mask')
        mask = mask.astype(bool)
        base, sparse = load(folder, 'p1'), load(folder, 'cesaa')
        candidates = {method: load(folder, method) for method in METHODS}
        for reference in ['ref_1024', 'ref_256']:
            ref = load(folder, reference)
            for bg in [0., .25, .5, .75, 1.]:
                b, r = composite_over(base, bg), composite_over(ref, bg)
                e0 = np.square(b-r).mean(-1, dtype='d')
                fixed0 = composite_over(np.where(mask[..., None], sparse, base), bg)
                baseline_mse = mse(fixed0, r)
                for method, candidate in candidates.items():
                    a = composite_over(candidate, bg)
                    e1 = np.square(a-r).mean(-1, dtype='d')
                    fixed = np.where(mask[..., None], fixed0, a)
                    # Check that mask-inside pixels remain bit-identical.
                    assert np.array_equal(fixed[mask], fixed0[mask])
                    rows.append(dict(scene=f'S{i}', method=method, reference=reference,
                        background=bg, delta_p1=db(e1.mean())-db(e0.mean()),
                        delta_fixed=db(mse(fixed, r))-db(baseline_mse),
                        delta_mse_inside=float((e1-e0)[mask].sum()),
                        delta_mse_outside=float((e1-e0)[~mask].sum())))
        print(f'S{i} analyzed', flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output, 'moment_phase_ablation', analyze(args.capture))
