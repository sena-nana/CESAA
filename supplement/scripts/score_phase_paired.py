"""Evaluate paired D3D12 captures and the S5 kernel controls."""
import csv
import sys
from pathlib import Path
import numpy as np
from quality_study import load, composite_over, db, mse, write
from compare_study import read_mask, SCENES
from analyze_moment_phase import METHODS

paired, box, archive, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)
rows, controls, samples = [], [], []
previous = {}
for scene in SCENES[:16]:
    p = paired / scene
    original = archive / scene
    ref = load(original, 'ref_1024')
    assert np.array_equal(load(original, 'ref_64'), load(p, 'ref_64')), scene
    base, test = [load(p, k) for k in ('baseline', 'residual')]
    m, n = [read_mask(p, k) for k in ('baseline', 'residual')]
    for im, mask, name in [(base, m, 'p1'), (test, n, 'moment_residual_only')]:
        diff = np.abs(im[~mask] - load(p, name)[~mask]).max()
        assert diff == 0, (scene, name, diff)
    with (p / 'tile_times.csv').open() as f:
        data = list(csv.DictReader(f))
    times = {(int(r['pair']), r['method']): float(r['total_ms'])*1000 for r in data}
    assert len(times) == len(data) == 80
    a, b = [np.array([times[i, k] for i in range(40)]) for k in ('baseline', 'residual')]
    assert np.all(np.isfinite(a+b)) and min(a.min(), b.min()) > 0
    samples.extend(dict(scene=scene, pair=i, baseline_us=a[i], residual_us=b[i]) for i in range(40))
    gains = []
    for bg in [0., .25, .5, .75, 1.]:
        target = composite_over(ref, bg)
        x, y = [composite_over(im, bg)-target for im in (base, test)]
        gains.append(db(np.mean(y*y,dtype='d'))-db(np.mean(x*x,dtype='d')))
    steps = ['', '']
    if scene.startswith('H3'):
        if previous:
            steps = [1000*np.sqrt(mse(v, previous[k])) for k, v in enumerate((x, y))]
        previous = {0: x, 1: y}
    rows.append(dict(scene=scene, baseline=int(m.sum()), residual=int(n.sum()), flips=int((m!=n).sum()),
                     white=gains[-1], black=gains[0], mean=np.mean(gains), worst=min(gains),
                     baseline_us=np.median(a), residual_us=np.median(b), paired_us=np.median(b-a),
                     base_step=steps[0], test_step=steps[1]))
    print(scene, *(round(float(rows[-1][k]),6) for k in ('white','black','worst','flips','paired_us')),flush=True)
    if scene == 'S5':
        target = composite_over(ref, 1.)
        for kernel, folder in [('mitchell',p), ('box',box/scene)]:
            assert np.array_equal(load(folder,'ref_64'),load(p,'ref_64'))
            for method in ['p1']+METHODS+['fixed_step','short_axis','no_r2','legacy_interp']:
                image = load(folder,method)
                fixed = np.where(m[...,None], base, image)
                controls.append(dict(kernel=kernel, method=method,
                    p1=db(mse(composite_over(image,1.),target)),
                    fixed=db(mse(composite_over(fixed,1.),target))))
write(out,'moment_phase_paired',rows)
write(out,'moment_phase_samples',samples)
write(out,'moment_phase_controls',controls)
