"""Score actual runtime alpha-probe variants. Run from repository root."""
import csv,sys
from pathlib import Path
import numpy as np
from quality_study import load,composite_over
from compare_study import read_mask
rows=[]
for root,archive in zip(sys.argv[1:-1:2],sys.argv[2:-1:2]):
 root,archive=Path(root),Path(archive)
 for scene in sorted(p for p in root.iterdir() if p.is_dir() and (p/'baseline.f16').exists()):
  for name in ('scene.bin','ref_64.f16'):
   assert (scene/name).read_bytes()==(archive/scene.name/name).read_bytes()
  ref=load(archive/scene.name,'ref_1024')
  for api,p in [('D3D12',scene),('Vulkan',scene/'vk')]:
   base=load(p,'baseline')
   base_mask=read_mask(p,'baseline'); base_p1=load(p,'p1')
   assert np.array_equal(base[~base_mask],base_p1[~base_mask])
   data=list(csv.DictReader((p/'compare.csv').open()))
   assert len(data)==200
   assert {(int(r['pair']),r['method']) for r in data}=={(i,k) for i in range(40) for k in ['baseline','exact','compact','mean','gated']}
   times={(int(r['pair']),r['method']):float(r['total_ms'])*1000 for r in data}
   assert all(np.isfinite(v) and v>0 for v in times.values())
   t0=np.array([times[i,'baseline'] for i in range(40)])
   for k,label in [('exact','full'),('compact','alpha50'),('mean','alpha90'),('gated','control')]:
    im=load(p,k); mask=read_mask(p,k); p1=load(p,k+'_p1')
    assert np.array_equal(im[~mask],p1[~mask])
    t=np.array([times[i,k] for i in range(40)])
    row=dict(scene=scene.name,api=api,variant=label,ratio=np.median(t)/np.median(t0),paired_us=np.median(t-t0),p95_us=np.percentile(t,95))
    for bg,name in [(0.,'black'),(1.,'white')]:
     target=composite_over(ref,bg).astype('d')
     e0=np.sum((composite_over(base,bg).astype('d')-target)**2)
     e1=np.sum((composite_over(im,bg).astype('d')-target)**2)
     row[name]=10*np.log10(e0/e1)
    rows.append(row)
out=Path(sys.argv[-1])
with out.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for api in ['D3D12','Vulkan']:
 for label in ['full','alpha50','alpha90','control']:
  for family in ['S1','H3','B','M']:
   g=[r for r in rows if r['api']==api and r['variant']==label and (r['scene']==family if family=='S1' else r['scene'].startswith(family))]
   if g: print(api,label,family,'white/black/ratio',*[round(float(np.mean([r[k] for r in g])),6) for k in ['white','black','ratio']])
