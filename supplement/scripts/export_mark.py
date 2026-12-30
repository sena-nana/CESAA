"""Export eight local SDK Mark poses. Assets are never copied into source."""
import ctypes as c
import json, struct, sys
from pathlib import Path
import numpy as np
from PIL import Image

root, out = map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
sdk = c.CDLL(str(root/'Core/dll/windows/x86_64/Live2DCubismCore.dll'))
def fn(name,restype,args):
    f = getattr(sdk,name); f.restype=restype; f.argtypes=args
    return f
P=c.c_void_p; I=c.c_int; F=c.c_float
def get(name,t): return fn('csmGet'+name,t,[P])(model)
def aligned(n):
    b=c.create_string_buffer(n+64)
    return b,P((c.addressof(b)+63)&~63)
path=root/'Samples/Resources/Mark'
moc=(path/'Mark.moc3').read_bytes()
buf,ptr=aligned(len(moc));c.memmove(ptr,moc,len(moc))
assert fn('csmReviveMocInPlace',P,[P,c.c_uint])(ptr,len(moc))
n=fn('csmGetSizeofModel',c.c_uint,[P])(ptr)
mb,mp=aligned(n)
model=fn('csmInitializeModelInPlace',P,[P,P,c.c_uint])(ptr,mp,n)
assert model
count=get('DrawableCount',I)
ip=c.POINTER(I); fp=c.POINTER(F)
def ints(name):return np.ctypeslib.as_array(get('Drawable'+name,ip),shape=(count,)).copy()
flags=np.ctypeslib.as_array(get('DrawableConstantFlags',c.POINTER(c.c_ubyte)),shape=(count,)).copy()
assert not np.any(flags & 8), 'Inverted clipping needs an explicit implementation'
assert set(ints('TextureIndices'))=={0}
vc,ic,mc=ints('VertexCounts'),ints('IndexCounts'),ints('MaskCounts')
vp=get('DrawableVertexPositions',c.POINTER(fp));uv=get('DrawableVertexUvs',c.POINTER(fp))
ix=get('DrawableIndices',c.POINTER(c.POINTER(c.c_ushort)))
masks=get('DrawableMasks',c.POINTER(ip))
tex=Image.open(path/'Mark.2048/texture_00.png').convert('RGBA')
size=tex.width
assert tex.size==(size,size)
pc=get('ParameterCount',I)
ids=get('ParameterIds',c.POINTER(c.c_char_p))
vals=get('ParameterValues',fp)
default=np.ctypeslib.as_array(get('ParameterDefaultValues',fp),shape=(pc,)).copy()
for pose in range(8):
    for i in range(pc):
        vals[i]=default[i]
        name=ids[i].decode()
        if name=='ParamAngleX':vals[i]=-20+40*pose/7
        if name=='ParamAngleY':vals[i]=8*np.sin(pose*.3)
        if name=='ParamBodyAngleX':vals[i]=-6+12*pose/7
    fn('csmUpdateModel',None,[P])(model)
    order=ints('RenderOrders') if hasattr(sdk,'csmGetDrawableRenderOrders') else np.arange(count)
    if not hasattr(sdk,'csmGetDrawableRenderOrders'):
        # SDK 5.3 exposes a unified order array. Mark has no offscreens.
        order=np.ctypeslib.as_array(get('RenderOrders',ip),shape=(count,)).copy()
    op=np.ctypeslib.as_array(get('DrawableOpacities',fp),shape=(count,))
    verts=[];indices=[];draws=[]
    for i in range(count):
        xy=np.ctypeslib.as_array(vp[i],shape=(vc[i]*2,)).reshape(-1,2).copy()
        tc=np.ctypeslib.as_array(uv[i],shape=(vc[i]*2,)).reshape(-1,2).copy()
        # Fixed orthographic transform across all poses, no per-pose fitting.
        xy[:,0]*=1.35
        xy[:,1]=xy[:,1]*2.4+.1
        tc[:,1]=1-tc[:,1]
        start=len(indices);offset=len(verts)
        verts.extend(np.concatenate([xy,tc],1))
        indices.extend(np.ctypeslib.as_array(ix[i],shape=(ic[i],))+offset)
        blend=1 if flags[i]&2 else 2 if flags[i]&1 else 0
        draws.append((int(ic[i]),start,blend,float(op[i]),1.,1.,1.,-1))
    groups={};maskdraw=[];colors=[]
    for i in np.argsort(order,kind='stable'):
        if op[i]<=0:continue
        key=tuple(int(masks[i][j]) for j in range(mc[i]))
        d=list(draws[i])
        if key:
            if key not in groups:
                groups[key]=len(groups)
                for j in key:
                    md=list(draws[j]);md[-1]=groups[key];md[2]=0
                    maskdraw.append(md)
            d[-1]=groups[key]
        colors.append(d)
    assert len(groups)<=64
    f=out/f'M{pose}.raw'
    with f.open('wb') as w:
        w.write(struct.pack('<6I',size,1,len(verts),len(indices),len(maskdraw),len(colors)))
        w.write(np.asarray(verts,dtype='<f4').tobytes())
        w.write(np.asarray(indices,dtype='<u4').tobytes())
        for d in maskdraw+colors:w.write(struct.pack('<IIIffffi',*d))
        w.write(np.asarray(tex).tobytes())
    print(pose,count,len(groups),np.min(verts,axis=0)[:2],np.max(verts,axis=0)[:2])
(out/'manifest.json').write_text(json.dumps(dict(model='SDK Mark',poses=8,texture_size=size,
    parameters='AngleX [-20,20], AngleY 8 sin(.3 pose), BodyAngleX [-6,6]',
    physics=False,local_only=True),indent=2))
