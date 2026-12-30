"""Offline stencil interventions. Pass capture/archive pairs followed by output."""
import csv
import sys
from pathlib import Path
import numpy as np
from compare_study import SCENES, read_mask
from quality_study import load, composite_over, write

paths = list(map(Path, sys.argv[1:]))
assert len(paths) >= 3 and len(paths) % 2 == 1
split = (paths[0]/'spv/phase1.hlsl').read_text().startswith('#define PHASE_MODE 3\n')
mode4 = int((paths[0]/'spv/phase4.hlsl').read_text().splitlines()[0].split()[-1])
sweep = mode4 == 11
modes = [3,9,10,11] if sweep else [3,6,7,8] if split else [2,3,4,5]
labels = ['full','low','mid','high'] if sweep else ['full','zero','higher','weight'] if split else ['exact','compact','mean','gated']
rows = []
methods = ['baseline', 'exact', 'compact', 'mean', 'gated']
for root, archive in zip(paths[:-1:2], paths[1:-1:2]):
    scenes = [f'B{i}' for i in range(8)] if (root/'B0').exists() else SCENES[16:] if (root/'M0').exists() else SCENES[:16]
    for i, k in enumerate(methods[1:], 1):
        assert f'#define PHASE_MODE {modes[i-1]}\n' in (root/f'spv/phase{i}.hlsl').read_text()
    for scene in scenes:
        src = root/scene
        for file in ['scene.bin', 'ref_64.f16']:
            assert (src/file).read_bytes() == (archive/scene/file).read_bytes(), (scene,file)
        ref = load(archive/scene, 'ref_1024')
        for api, p in [('D3D12',src), ('Vulkan',src/'vk')]:
            with (p/'compare.csv').open() as f:
                data = list(csv.DictReader(f))
            times = {(int(r['pair']), r['method']): float(r['total_ms'])*1000 for r in data}
            assert len(times) == len(data) == 200
            for k in methods:
                t = np.array([times[j,k] for j in range(40)])
                assert np.isfinite(t).all() and t.min() > 0
                x = load(p,k)
                m = read_mask(p,k)
                first = load(p,'p1' if k=='baseline' else k+'_p1')
                assert not np.any((x!=first).any(-1) & ~m)
                if k == 'baseline':
                    base, old, t0 = x, m, t
                    targets = []
                    for bg in (0.,1.):
                        target = composite_over(ref,bg)
                        err = (composite_over(base,bg)-target).astype('d')**2
                        targets.append((target,err,err.sum()))
                    continue
                if k == 'exact':
                    phase, phase_mask = x,m
                row = dict(scene=scene,api=api,method=labels[methods.index(k)-1],selected=m.sum(),lost=(old&~m).sum(),
                           added=(m&~old).sum(),shared_diff=((x!=base).any(-1)&old&m).sum(),
                           mask_diff_first_variant=(m!=phase_mask).sum(),rgba_diff_first_variant=(x!=phase).any(-1).sum(),
                           paired_us=np.median(t-t0),ratio=np.median(t)/np.median(t0),
                           p95_us=np.percentile(t,95),base_p95_us=np.percentile(t0,95))
                use = (x!=base).any(-1) | ((first!=base).any(-1)&~old)
                for bg,label in enumerate(['black','white']):
                    target,err,total = targets[bg]
                    live = ((composite_over(x[use],float(bg))-target[use]).astype('d')**2-err[use]).sum(-1)
                    fixed = ((composite_over(first[use],float(bg))-target[use]).astype('d')**2-err[use]).sum(-1)
                    for mode,delta in [('live',live.sum()),('fixed',fixed[~old[use]].sum()),
                                       ('union',live[~(old[use]&~m[use])].sum())]:
                        row[label+'_'+mode] = -10*np.log10(1+delta/total)
                rows.append(row)
        print(scene,flush=True)
paths[-1].mkdir(parents=True,exist_ok=True)
write(paths[-1],'phase_sweep_union' if sweep else 'phase_split_union' if split else 'phase_fast_union',rows)
for api in ('D3D12','Vulkan'):
    for k in labels:
        group = [r for r in rows if r['api']==api and r['method']==k]
        print(api,k,'shared',sum(r['shared_diff'] for r in group),'flips',sum(r['mask_diff_first_variant'] for r in group),
              'median ratio',np.median([r['ratio'] for r in group]))
        for prefix in ('S1','H3','M','B'):
            sub = [r for r in group if r['scene'].startswith(prefix)]
            if not sub:
                continue
            print(prefix, np.round([np.mean([r[c] for r in sub]) for c in
                 ['black_live','black_union','white_live','white_union','lost','selected']],6))
