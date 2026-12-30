"""B sequence repeat check and baseline-mask reconstruction counterfactual."""
from pathlib import Path
import sys
import numpy as np
from quality_study import load, composite_over, mse, write
from compare_study import read_mask

first, second, archive, out = map(Path,sys.argv[1:])
rows = []
for i in range(8):
    scene = f'B{i}'
    ref = load(archive/scene,'ref_1024')
    for api, sub in [('D3D12',''),('Vulkan','vk')]:
        a,b = [root/scene/sub for root in (first,second)]
        base = load(a,'baseline')
        mask = read_mask(a,'baseline')
        active = np.any(ref!=0,axis=-1) | np.any(base!=0,axis=-1)
        for key in ['baseline','exact','compact','mean','gated']:
            x,y = [load(p,key) for p in (a,b)]
            assert np.array_equal(read_mask(a,key),read_mask(b,key))
            p1 = load(a,key+'_p1' if key!='baseline' else 'p1')
            fixed = np.where(mask[...,None],base,p1)
            use = active | np.any(fixed!=0,axis=-1) | np.any(x!=0,axis=-1)
            row = dict(scene=scene,api=api,method=key,repeat_max=float(np.abs(x-y).max()))
            for bg,label in [(0.,'black'),(1.,'white')]:
                target = composite_over(ref[use],bg)
                err = [mse(composite_over(im[use],bg),target) for im in (base,fixed,x)]
                row[label+'_fixed'] = 10*np.log10(err[0]/err[1])
                row[label+'_live'] = 10*np.log10(err[0]/err[2])
            rows.append(row)
write(out,'phase_braid_fixed',rows)
