"""Paired quality and timing analysis for the selector study."""
import csv
from pathlib import Path
import numpy as np
from quality_study import load, write, white, db, mse, composite_over

SCENES=[f"S{i}" for i in range(1,7)]+["H1","H2"]+[f"H3_f{i}" for i in range(8)]+[f"M{i}" for i in range(8)]
METHODS=["baseline","tile","hist"]+[f"a{i}" for i in (32,48,64,80,96,128,192)]
SHAPE=(720,1280)

def read_mask(folder,name):
 a=np.fromfile(folder/f"{name}.u8",dtype="u1").reshape(SHAPE)
 if not np.isin(a,[0,1]).all(): raise ValueError((folder,name,"not binary"))
 return a.astype(bool)

def tiles(a):
 return a.reshape(45,16,80,16).sum(axis=(1,3))

def read_timing(folder):
 with (folder/"compare.csv").open(newline="") as f: data=list(csv.DictReader(f))
 expected={(str(c),m) for c in range(40) for m in METHODS}
 if len(data)!=400 or {(r["pair"],r["method"]) for r in data}!=expected: raise ValueError((folder,"incomplete timing"))
 arrays={}
 for m in METHODS:
  group=sorted((r for r in data if r["method"]==m),key=lambda r:int(r["pair"]))
  for key in ("total_ms","classify_ms","dispatch_ms"):
   a=np.array([float(r[key])*1000 for r in group])
   if not np.isfinite(a).all() or np.any(a<0): raise ValueError((folder,m,key))
   arrays[m,key]=a
 return data,arrays

def summarize_timing(arrays,method):
 b=arrays["baseline","total_ms"][20:]
 a=arrays[method,"total_ms"]
 return dict(train_us=np.median(a[:20]),test_us=np.median(a[20:]),test_p95_us=np.percentile(a[20:],95),
 paired_delta_us=np.median(a[20:]-b),ratio=np.median(a[20:])/np.median(b),
 classify_us=np.median(arrays[method,"classify_ms"][20:]),dispatch_us=np.median(arrays[method,"dispatch_ms"][20:]))

def features(image,old):
 z=np.pad(image,((1,1),(1,1),(0,0)),mode="edge")
 c=image;l,r,u,d=z[1:-1,:-2],z[1:-1,2:],z[:-2,1:-1],z[2:,1:-1]
 de=np.maximum.reduce([np.abs(q-c) for q in (l,r,u,d)])
 cu=np.maximum(abs(l+r-2*c),abs(u+d-2*c))
 score=np.maximum(np.max(np.abs(np.sqrt(np.maximum(c[...,:3],0))-np.sqrt(np.maximum(l[...,:3],0))),axis=-1),de[...,3])
 return old,score

def examine(folder,reference):
 old=read_mask(folder,"baseline"); p1=load(folder,"p1"); full=load(folder,"full" if folder.name=="vk" else "aniso8")
 target=white(reference)
 e0,e1=[np.mean((white(x)-target)**2,axis=-1,dtype="d") for x in (p1,full)]
 gain=e0-e1; flat=np.sort(gain.ravel())[::-1].cumsum()
 pred=read_mask(folder,"hist")
 if not np.array_equal(pred,read_mask(folder,"tile")): raise ValueError((folder,"tile/hist discrepancy"))
 output={}; residuals={}; oldedge=[np.diff(old,axis=i) for i in (0,1)]
 masks={m:read_mask(folder,m) for m in METHODS}
 images={m:load(folder,m) for m in METHODS}
 for method in METHODS:
  mask=masks[method]
  if method in ("tile","hist") and not np.array_equal(tiles(mask),tiles(old)): raise ValueError((folder,method,"budget mismatch"))
  k=int(mask.sum()); error=np.where(mask,e1,e0).mean()
  image=images[method]
  residual=white(image)-target; residuals[method]=residual
  pairs=np.concatenate([np.diff(residual,axis=i)[oldedge[i]] for i in (0,1)])
  equivalent_difference=max((float(np.max(np.abs(image-images[m]))) for m in METHODS
                            if m!=method and np.array_equal(mask,masks[m])),default=0.)
  output[method]=dict(selected=k,swaps=int((mask&~old).sum()),equivalent_mask_max_difference=equivalent_difference,
   psnr=db(np.mean(residual**2)),black_db=db(mse(composite_over(image,0),composite_over(reference,0))),
   alpha_x1000=1000*np.sqrt(mse(image[...,3],reference[...,3])),
   linear_x1000=1000*np.sqrt(mse(image[...,:3],reference[...,:3])),
   boundary_p95=1000*np.percentile(np.abs(pairs).mean(-1),95),
   predicted_db=db(error),oracle_db=db((e0.sum()-(flat[k-1] if k else 0))/old.size),
   oracle_gap_db=db((e0.sum()-(flat[k-1] if k else 0))/old.size)-db(error),
   negative_pct=100*np.mean(gain[mask]<0),negative_cost=float(-gain[mask & (gain<0)].sum()/e0.sum()),
   missed_gain_pct=float(gain[~mask & (gain>0)].sum()/max(gain[gain>0].sum(),1e-30)),
   substitution_delta_db=db(np.mean(residual**2))-db(error),delta_db=0,delta_black_db=0)
 for row in output.values():
  row["delta_db"]=row["psnr"]-output["baseline"]["psnr"]
  row["delta_black_db"]=row["black_db"]-output["baseline"]["black_db"]
 return output,residuals


def main():
 import sys
 out=Path(sys.argv[1]); roots=[Path(x) for x in sys.argv[2:]]
 out.mkdir(parents=True,exist_ok=True)
 quality=[];timing=[];samples=[]; temporal=[]
 for run,root in enumerate(roots,1):
  prior={}
  scenes=sorted(p.name for p in root.iterdir() if p.is_dir() and (p/"ref_1024.f16").exists())
  for scene in scenes:
   ref=load(root/scene,"ref_1024")
   for api in ("D3D12","Vulkan"):
    folder=root/scene/("vk" if api=="Vulkan" else "")
    data,arrays=read_timing(folder)
    for row in data: samples.append(dict(run=run,api=api,scene=scene,**row))
    metrics,residuals=examine(folder,ref)
    for method in METHODS:
     quality.append(dict(run=run,api=api,scene=scene,method=method,**metrics[method]))
     timing.append(dict(run=run,api=api,scene=scene,method=method,**summarize_timing(arrays,method)))
     if scene.startswith(("H3_f","M")):
      key=(api,scene.split('_f')[0] if scene.startswith('H3_f') else 'M',method)
      if key in prior:
       temporal.append(dict(run=run,api=api,scene=scene,method=method,
         residual_step_x1000=1000*np.sqrt(mse(residuals[method],prior[key]))))
      prior[key]=residuals[method]
    print(run,api,scene,flush=True)
 write(out,"selector_quality",quality)
 write(out,"selector_timings",timing)
 write(out,"selector_samples",samples)
 write(out,"selector_temporal",temporal)

if __name__=="__main__": main()
