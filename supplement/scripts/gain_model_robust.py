from pathlib import Path
import sys, numpy as np, csv
sys.path.insert(0,str(Path(__file__).parent))
from gain_model import extract,fit,predict
from compare_study import composite_over,db,load,read_mask,write

def label(p,api):
 q,old,x,_,active,a,full,ref=extract(p,api)
 gains=[]
 for bg in (0,.25,.5,.75,1):
  target=composite_over(ref,bg)
  e,f=[((composite_over(v,bg)-target)**2).mean(-1) for v in (a,full)]
  gains.append(e-f)
 return q,old,x,np.stack(gains),a,full,ref

def choose(old,score):
 def blocks(z): return z.reshape(45,16,80,16).transpose(0,2,1,3).reshape(-1,256)
 ks=blocks(old).sum(1); sb=blocks(score); out=np.zeros((45*80,256),bool)
 for i,k in enumerate(ks):
  if k: out[i,np.argsort(sb[i],kind='stable')[-k:]]=1
 return out.reshape(45,80,16,16).transpose(0,2,1,3).reshape(720,1280)

def main():
 root,braids,mark,out=map(Path,sys.argv[1:5]);out.mkdir(parents=True,exist_ok=True)
 xs=[];ys=[]
 for s in [f'S{i}' for i in range(1,7)]:
  q,old,x,g,*_=label(root/s,'D3D12'); xs.append(np.clip(np.rint(x[old|np.any(g>0,0)].T*256),0,511).astype('i')); ys.append(np.min(g,0)[old|np.any(g>0,0)])
 model=fit(np.concatenate(xs,1),np.concatenate(ys),4)
 rows=[]
 scenes=[f'H{i}' for i in (1,2)]+[f'H3_f{i}' for i in range(8)]+[f'B{i}' for i in range(8)]+[f'M{i}' for i in range(8)]
 for scene in scenes:
  p=braids/scene if scene.startswith('B') else mark/scene if scene.startswith('M') else root/scene
  for api in ('D3D12','Vulkan'):
   q,old,x,g,a,full,ref=label(p,api)
   score=predict(model,np.clip(np.rint(x.reshape(-1,10).T*256),0,511).astype('i')).reshape(old.shape)
   mask=choose(old,score); base=np.where(old[...,None],full,a); img=np.where(mask[...,None],full,a)
   ds=[]
   for j,bg in enumerate((0,.25,.5,.75,1)):
    target=composite_over(ref,bg)
    eb=np.mean((composite_over(base,bg)-target)**2); ei=np.mean((composite_over(img,bg)-target)**2)
    ds.append(db(ei)-db(eb))
   rows.append(dict(scene=scene,api=api,mean_gain=np.mean(ds),worst_gain=np.min(ds),white_gain=ds[-1],black_gain=ds[0],selected=int(mask.sum()),negative_worst_pct=100*np.mean(np.min(g,0)[mask]<0)))
  print(scene,flush=True)
 write(out,'gain_robust_holdout',rows)
if __name__=='__main__':main()
