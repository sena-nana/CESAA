"""Score mixed-kernel and continuous-filter upper bounds from captured D3D12 output."""
from pathlib import Path
import sys, numpy as np
from compare_study import *
from quality_study import composite_over

root=Path(sys.argv[1]); rows=[]
kernels=['p1','aniso8','aniso16','aniso0','ewa0','ewa1']
for scene in SCENES[:6]:
 p=root/scene
 ref=load(p,'ref_1024').astype('d')
 old=read_mask(p,'baseline')
 k=int(old.sum())
 imgs={name:load(p,name).astype('d') for name in kernels}
 x=imgs['p1']
 target=composite_over(ref,1)
 errors={n:((composite_over(v,1)-target)**2).mean(-1,dtype='d') for n,v in imgs.items()}
 gains=np.stack([errors['p1']-errors[n] for n in kernels[1:]],-1)
 winner=np.argmax(gains,axis=-1); best=np.maximum(gains.max(-1),0)
 rows.append(dict(scene=scene,k=k,aniso8=db(errors['aniso8'].mean()),
   binary_global=db((errors['p1'].sum()-np.partition(best.ravel(),-k)[-k:].sum())/old.size),
 binary_fixed_mask=db((errors['p1'].sum()-best[old].sum())/old.size),
   continuous_mixed='requires moment solver'))
 # exact separable quadratic for independent blend weights across candidate kernels
 # min_{sum w<=1,w>=0} ||r - sum w_i d_i||^2 is a small simplex QP
 # solve projected gradient per pixel and cap compute to existing K
 d=np.stack([composite_over(imgs[n],1)-composite_over(x,1) for n in kernels[1:]],-1)
 d=np.concatenate([np.zeros_like(d[...,:1]),d],axis=-1)
 p1=load(p,'p1').astype('d')
 target_delta=target-composite_over(p1,1)
 flatd=d.reshape(-1,3,6); flatt=target_delta.reshape(-1,3)
 # deterministic projected gradient, 96 iterations, simplex weights
 w=np.zeros((len(flatt),6)); gram=np.einsum('nci,ncj->nij',flatd,flatd)
 rhs=np.einsum('nci,nc->ni',flatd,flatt)
 # The trace is a conservative upper bound on each positive-semidefinite Gram matrix.
 lips=max(np.einsum('nii->n',gram).max(),1e-9)
 for _ in range(64):
  q=w+(rhs-np.einsum('nij,nj->ni',gram,w))/lips
  z=np.sort(q,axis=1)[:,::-1]
  css=np.cumsum(z,axis=1)-1
  cond=z-css/np.arange(1,7)[None,:]>0
  rho=cond.sum(1)
  theta=css[np.arange(len(q)),rho-1]/rho
  w=np.maximum(q-theta[:,None],0)
 pred=np.einsum('nci,ni->nc',flatd,w)
 err=((pred-flatt)**2).mean(1)
 # select K greatest per-pixel reductions relative Pass1
 gain=errors['p1'].ravel()-err
 rows[-1]['continuous_selected']=db((errors['p1'].sum()-np.partition(np.maximum(gain,0),-k)[-k:].sum())/old.size)
 write(root,'reconstruction_mixed',rows)
 print(scene,rows[-1],flush=True)
