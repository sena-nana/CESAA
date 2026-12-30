"""Offline upper bounds. Supply the original selector and braid capture roots."""
import argparse
from pathlib import Path
import numpy as np
from quality_study import load, white, db, write, FULL
from compare_study import SCENES, read_mask


def inner(x, y):
    # E[(C - b A)(D - b B)] averaged over channels, b uniform on [0,1].
    u, v = x[..., 3], y[..., 3]
    return ((x[..., :3] - .5*u[..., None]) *
            (y[..., :3] - .5*v[..., None])).mean(-1) + u*v/12


def gains(x, direction):
    a = inner(direction, direction)
    b = inner(x, direction)
    w = np.divide(-b, a, out=np.zeros_like(a), where=a > 0).clip(0, 1)
    return np.maximum(0, -2*b-a), np.maximum(0, -w*(2*b+w*a))


def best(g, k):
    return np.partition(g.ravel(), -k)[-k:].sum() if k else 0.


def local(g, mask):
    def blocks(a):
        return a.reshape(45, 16, 80, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    k = blocks(mask).sum(1)
    return (np.sort(blocks(g))[:, ::-1] * (np.arange(256) < k[:, None])).sum()


def measure(folder, ref, vk):
    p = folder / 'vk' if vk else folder
    m = read_mask(p, 'baseline')
    k = int(m.sum())
    a = load(p, 'p1').astype('d')
    x = a - ref
    e = inner(x, x)
    f = load(p, 'full' if vk else 'aniso8').astype('d')
    binary, blend = gains(x, f-a)
    def score(g):
        return db((e.sum()-best(g, k))/m.size)
    base = db(np.where(m, inner(f-ref, f-ref), e).mean())
    r = white(ref)
    e0, e1 = [((white(t.astype('f'))-r)**2).mean(-1, dtype='d') for t in (a, f)]
    g = e0-e1
    def w(total):
        return db((e0.sum()-total)/m.size)
    row = dict(scene=folder.name, api='Vulkan' if vk else 'D3D12', budget=k,
               white_base=w(g[m].sum()), white_local=w(local(g,m)), white_global=w(best(g,k)),
               gray_base=base, gray_binary=score(binary), gray_blend=score(blend))
    if not vk:
        for name in FULL[1:]:
            one, two = gains(x, load(p,name)-a)
            np.maximum(binary, one, out=binary)
            np.maximum(blend, two, out=blend)
        row.update(gray_multi=score(binary), gray_multi_blend=score(blend))
    else:
        row.update(gray_multi='', gray_multi_blend='')
    assert row['white_global']+1e-7 >= row['white_local'] >= row['white_base']-1e-7
    assert row['gray_blend']+1e-7 >= row['gray_binary'] >= base-1e-7
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('original','braids','out'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows = []
    for scene in SCENES + [f'B{i}' for i in range(8)]:
        folder = (args.braids if scene.startswith('B') else args.original)/scene
        ref = load(folder,'ref_1024')
        for vk in [False, True]:
            rows.append(measure(folder,ref,vk))
        print(scene, flush=True)
    write(args.out,'reconstruction',rows)
