from pathlib import Path
import json,sys,numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from gain_model import fit,predict
from gain_model_robust import label,choose
from compare_study import composite_over,db,write

def context(x,old):
 if x.ndim != 3 or x.shape[-1] != 4 or x.shape[:2] != old.shape:
  raise ValueError('Context features require an RGBA image matching the mask')
 h,w=old.shape
 z=np.pad(x,((3,3),(3,3),(0,0)),mode='edge')
 c=x; feats=[old,c[...,3],c[...,0],c[...,1],c[...,2]]
 for dy,dx in ((0,1),(0,2),(1,0),(2,0),(1,1),(1,-1)):
  q=z[3+dy:3+dy+h,3+dx:3+dx+w]
  feats += [np.abs(q-c).max(-1),np.abs(q[...,3]-c[...,3])]
 for rad in (1,2,3):
  q=z[3-rad:3-rad+h,3:3+w]
  r=z[3+rad:3+rad+h,3:3+w]
  u=z[3:3+h,3-rad:3-rad+w]
  d=z[3:3+h,3+rad:3+rad+w]
  feats += [np.maximum(np.abs(q+r-2*c),np.abs(u+d-2*c)).max(-1),
            np.maximum(np.abs(q[...,3]+r[...,3]-2*c[...,3]),np.abs(u[...,3]+d[...,3]-2*c[...,3]))]
 # Luminance statistics exclude the center pixel.
 for dy in range(-2,3):
  for dx in range(-2,3):
   if dx or dy:
    q=z[3+dy:3+dy+h,3+dx:3+dx+w]
    lumq=.2126*q[...,0]+.7152*q[...,1]+.0722*q[...,2]
    feats += [lumq]
 arr=np.stack(feats,-1)
 # Mean, standard deviation, maximum and minimum luminance.
 base=arr[...,:-24]
 neigh=arr[...,-24:]
 arr=np.concatenate([base,neigh.mean(-1,keepdims=True),neigh.std(-1,keepdims=True),
                     neigh.max(-1,keepdims=True),neigh.min(-1,keepdims=True)],-1)
 return arr

def shader(node):
 if "v" in node:return f"{node['v']:.9e}f"
 return f"(f[{node['i']}] < {node['c']/256:.9f}f ? {shader(node['l'])} : {shader(node['r'])})"

def main():
 import argparse
 parser=argparse.ArgumentParser()
 for name in ('root','braids','mark','out'):parser.add_argument(name,type=Path)
 parser.add_argument('--model',type=Path,help='Evaluate an already frozen tree without retraining')
 args=parser.parse_args()
 root,braids,mark,out=args.root,args.braids,args.mark,args.out
 out.mkdir(parents=True,exist_ok=True)
 if args.model:
  model=json.loads(args.model.read_text())
 else:
  xs=[];ys=[]
  for s in [f'S{i}' for i in range(1,7)]:
   q,old,_,g,a,*_=label(root/s,'D3D12'); f=context(a,old); active=old|np.any(g>0,0)
   xs.append(np.clip(np.rint(f[active].T*256),-511,511).astype('i'));ys.append(np.min(g,0)[active])
  model=fit(np.concatenate(xs,1),np.concatenate(ys),4)
 (out/'context_tree.json').write_text(json.dumps(model,indent=2))
 Path(__file__).resolve().parents[1].joinpath("shaders/context_gain.hlsl").write_text("float GainContext(float f[27]) { return "+shader(model)+"; }\n")
 rows=[]
 scenes=[f'H{i}' for i in (1,2)]+[f'H3_f{i}' for i in range(8)]+[f'B{i}' for i in range(8)]+[f'M{i}' for i in range(8)]
 for scene in scenes:
  p=braids/scene if scene.startswith('B') else mark/scene if scene.startswith('M') else root/scene
  for api in ('D3D12','Vulkan'):
   q,old,_,g,a,full,ref=label(p,api); f=context(a,old)
   score=predict(model,np.clip(np.rint(f.reshape(-1,f.shape[-1]).T*256),-511,511).astype('i')).reshape(old.shape)
   mask=choose(old,score); base=np.where(old[...,None],full,a); img=np.where(mask[...,None],full,a)
   ds=[]
   for bg in (0,.25,.5,.75,1):
    target=composite_over(ref,bg)
    ds.append(db(np.mean((composite_over(img,bg)-target)**2))-db(np.mean((composite_over(base,bg)-target)**2)))
   rows.append(dict(scene=scene,api=api,mean_gain=np.mean(ds),worst_gain=np.min(ds),white_gain=ds[-1],black_gain=ds[0],selected=int(mask.sum()),negative_worst_pct=100*np.mean(np.min(g,0)[mask]<0)))
  print(scene,flush=True)
 write(out,'gain_context_holdout',rows)
if __name__=='__main__':main()
