"""Compare matched live outputs. Arguments are capture/archive pairs followed by output."""
import csv
import sys
from pathlib import Path
import numpy as np
from quality_study import load, composite_over, db, write
from compare_study import read_mask, SCENES

methods = ['baseline','exact','compact','mean','gated']
paths = list(map(Path,sys.argv[1:]))
out = paths.pop()
out.mkdir(exist_ok=True,parents=True)
assert paths and len(paths)%2 == 0
quality, samples, attribution = [], [], []
for root,archive in zip(paths[::2],paths[1::2]):
    previous = {}
    scenes = SCENES[16:] if (root/'M0').exists() else SCENES[:16]
    if (root/'B0').exists():
        scenes = [f'B{i}' for i in range(8)]
    for scene in scenes:
        src = root/scene
        for name in ['scene.bin','ref_64.f16']:
            assert (src/name).read_bytes()==(archive/scene/name).read_bytes(), (scene,name)
        ref = load(archive/scene,'ref_1024')
        for api,p in [('D3D12',src),('Vulkan',src/'vk')]:
            with (p/'compare.csv').open() as f:
                rows = list(csv.DictReader(f))
            times = {(int(r['pair']),r['method']):float(r['total_ms'])*1000 for r in rows}
            assert len(rows)==len(times)==200
            images = [load(p,k) for k in methods]
            masks = [read_mask(p,k) for k in methods]
            active = (ref!=0).any(-1)
            for image in images:
                active |= (image!=0).any(-1)
            target = [composite_over(ref[active],bg) for bg in (0.,.25,.5,.75,1.)]
            for j,k in enumerate(methods):
                img,m = images[j],masks[j]
                p1 = load(p,k+'_p1' if j else 'p1')
                assert np.array_equal(img[~m],p1[~m]),(scene,api,k)
                t = np.array([times[i,k] for i in range(40)])
                assert np.isfinite(t).all() and t.min()>0
                samples.extend(dict(scene=scene,api=api,method=k,pair=i,us=v) for i,v in enumerate(t))
                if not j:
                    t0 = t
                a = img[active]
                errors = [composite_over(a,bg)-r for bg,r in zip((0.,.25,.5,.75,1.),target)]
                e = np.stack([(x*x).mean(-1,dtype='d') for x in errors])
                if not j:
                    base = e
                gain = 10*np.log10(base.sum(1)/e.sum(1))
                if scene=='S1':
                    for label,g in [('kept',m&masks[0]),('lost',~m&masks[0]),('added',m&~masks[0]),('outside',~m&~masks[0])]:
                        attribution.append(dict(api=api,method=k,region=label,pixels=int(g.sum()),
                           black_delta_pct=100*(e[0]-base[0])[g[active]].sum()/base[0].sum()))
                step = ''
                if scene.startswith(('H3','M','B')):
                    key = api,k,scene[0]
                    res = np.zeros_like(ref[...,:3])
                    res[active] = errors[-1]
                    if key in previous:
                        step = 1000*np.sqrt(np.mean((res-previous[key])**2,dtype='d'))
                    previous[key]=res
                quality.append(dict(api=api,scene=scene,method=k,white=gain[-1],black=gain[0],
                   mean=gain.mean(),worst=gain.min(),flips=int((m!=masks[0]).sum()),
                   selected=int(m.sum()),step=step,median_us=np.median(t),paired_us=np.median(t-t0),
                   ratio=np.median(t)/np.median(t0),diff_exact=np.max(abs(img-images[1])),
                   mask_diff_exact=int((m!=masks[1]).sum())))
        print(scene,flush=True)
for name,rows in [('quality',quality),('samples',samples),('s1',attribution)]:
    if rows:
        write(out,'phase_transfer_'+name,rows)
