"""Train and evaluate a signed gain regression tree for R5."""
from pathlib import Path
import json,sys,csv
import numpy as np
from compare_study import load,read_mask,composite_over,db,mse
from quality_study import write
NAMES=["oldHit","alpha","red","green","blue","alphaEdge","rgbEdge","alphaCurve","rgbCurve","peak"]

def extract(p,api):
 q=p/("vk" if api=="Vulkan" else "")
 a=load(q,"p1");full=load(q,"full" if api=="Vulkan" else "aniso8");ref=load(p,"ref_1024")
 old=read_mask(q,"baseline")
 z=np.pad(a,((1,1),(1,1),(0,0)),mode="edge");l,r,u,d=z[1:-1,:-2],z[1:-1,2:],z[:-2,1:-1],z[2:,1:-1]
 edge=np.maximum.reduce([abs(v-a) for v in (l,r,u,d)])
 curve=np.maximum(abs(l+r-2*a),abs(u+d-2*a))
 active=old|(a[...,3]>.001)|(edge[...,3]>.001)
 x=np.stack([old,a[...,3],a[...,0],a[...,1],a[...,2],edge[...,3],edge[...,:3].max(-1),curve[...,3],curve[...,:3].max(-1),a[...,:3].max(-1)],-1)
 t=np.zeros(old.shape,dtype='f')
 for bg in (0,1):
  target=composite_over(ref,bg)
  e,f=[((composite_over(v,bg)-target)**2).mean(-1) for v in (a,full)]
  t+=(e-f)/2
 return q,old,x,t,active,a,full,ref

def fit(x,y,depth):
 base=float(y.mean());best=(0.,None,None)
 for i in range(x.shape[0]):
  order=np.argsort(x[i]);v=y[order];xx=x[i,order]
  cs=np.cumsum(v);cnt=np.arange(1,len(v)+1)
  score=cs**2/cnt+(cs[-1]-cs)**2/(len(v)-cnt+1e-8)-cs[-1]**2/len(v)
  valid=(xx[:-1]<xx[1:]);score[:-1][~valid]=0
  if not valid.any():continue
  j=int(np.argmax(score[:-1]))
  if score[j]>best[0]:best=(float(score[j]),i,float((xx[j]+xx[j+1])/2))
 if depth==0 or best[1] is None:return {"v":base}
 _,i,c=best;m=x[i]<c
 return {"i":i,"c":c,"l":fit(x[:,m],y[m],depth-1),"r":fit(x[:,~m],y[~m],depth-1)}

def predict(node,x):
 out=np.empty(x.shape[1],dtype='f');stack=[(node,np.arange(x.shape[1]))]
 while stack:
  n,idx=stack.pop()
  if 'v'in n:out[idx]=n['v'];continue
  m=x[n['i'],idx]<n['c'];stack.extend([(n['l'],idx[m]),(n['r'],idx[~m])])
 return out

def shader(node,depth=0):
 pad="    "*depth
 if "v" in node:return pad+f"{node['v']:.9e}f"
 name=["oldHit","c.a","c.r","c.g","c.b","edge.a","rgbEdge","curve.a","rgbCurve","peak"][node["i"]]
 return (pad+f"({name} < {node['c']/256:.9f}f ?\n"+
         shader(node["l"],depth+1)+" :\n"+shader(node["r"],depth+1)+")")

def main():
 root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
 xs=[];ys=[]
 for s in [f"S{i}" for i in range(1,7)]:
  _,_,x,t,a,*_=extract(root/s,"D3D12");xs.append(np.clip(np.rint(x[a].T*256),0,511).astype('i'));ys.append(t[a])
 model=fit(np.concatenate(xs,1),np.concatenate(ys),4)
 (out/"gain_tree.json").write_text(json.dumps(model,indent=2))
 (Path(__file__).resolve().parents[1]/"shaders"/"gain_tree.hlsl").write_text(
  "float Gain(float oldHit, float4 c, float4 edge, float4 curve) {\n"
  "    float rgbEdge=max(edge.r,max(edge.g,edge.b));\n"
  "    float rgbCurve=max(curve.r,max(curve.g,curve.b));\n"
  "    float peak=max(c.r,max(c.g,c.b));\n    return "+shader(model,1)+";\n}\n")
 rows=[]
 for scene in [f"H{i}" for i in (1,2)]+[f"H3_f{i}" for i in range(8)]+[f"B{i}" for i in range(8)]:
  p=(Path(sys.argv[3])/scene) if scene.startswith("B") else root/scene
  for api in ("D3D12","Vulkan"):
   q,old,x,t,active,a,full,ref=extract(p,api);score=predict(model,np.clip(np.rint(x.reshape(-1,10).T*256),0,511).astype('i')).reshape(old.shape)
   def blocks(z):return z.reshape(45,16,80,16).transpose(0,2,1,3).reshape(-1,256)
   ks=blocks(old).sum(1);sb=blocks(score);mask=np.zeros(720*1280,dtype=bool).reshape(45,16,80,16).transpose(0,2,1,3).reshape(-1,256)
   for i,k in enumerate(ks):
    if k:mask[i,np.argsort(sb[i],kind='stable')[-k:]]=True
   mask=mask.reshape(45,80,256).reshape(45,80,16,16).transpose(0,2,1,3).reshape(720,1280)
   residual=np.where(mask[...,None],full-a,a)-ref
   oldres=np.where(old[...,None],full-a,a)-ref
   def white_error(im):return db(np.mean((composite_over(im,1)-composite_over(ref,1))**2))
   # Keep actual two-path composition by selecting each per-pixel output.
   image=np.where(mask[...,None],full,a)
   base=np.where(old[...,None],full,a)
   rows.append(dict(scene=scene,api=api,gain_db=white_error(image)-white_error(base),selected=int(mask.sum()),negative_selected_pct=100*np.mean(t[mask]<0)))
  print(scene,flush=True)
 write(out,'gain_holdout',rows)
if __name__=="__main__":main()
