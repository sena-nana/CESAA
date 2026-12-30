from pathlib import Path
import csv
import numpy as np
from quality_study import load
rows=[]
for root,scenes,archive in [('target/phase-diag-sh2/capture',['S1'],'target/cesaa-final-selector-repeat1'),('target/phase-diag-b2/capture',[f'B{i}' for i in range(8)],'target/cesaa-braids-1797668063236')]:
 for scene in scenes:
  p=Path(root)/scene
  for file in ['scene.bin','ref_64.f16']:
   assert (p/file).read_bytes()==(Path(archive)/scene/file).read_bytes()
  a,g=[load(p,k) for k in ['moment_diagnostic','geometry_diagnostic']]
  assert not np.array_equal(a,g)
  valid=(g[...,3]>0)&(a[...,0]>=0)
  assert valid.any()
  # Last visible anisotropic fragment. Cleared pixels and fast guards excluded.
  norm=np.sum(g[valid,:2]**2,axis=-1)
  assert abs(norm-1).max()<.002
  for c,name in enumerate(['raw_lod','projected_moment','old_variance','new_variance']):
   v=a[valid,c]
   assert np.isfinite(v).all() and v.min()>=0
   row=dict(scene=scene,quantity=name,pixels=len(v))
   row.update(zip(['min','p50','p90','p99','max'],np.percentile(v,[0,50,90,99,100])))
   rows.append(row)
with open('paper/supplement/results/phase_diagnostic_validated.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in rows:
 if r['quantity']=='raw_lod': print(r)
