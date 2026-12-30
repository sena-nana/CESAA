"""Check the default switch bounds and probe the linearized CPU spatial filter."""
import sys
from pathlib import Path

import numpy as np

from quality_study import write
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import cesaa_reference_demo as demo


def warp(x):
    f = x % 1
    return np.floor(x) + f * (.4621 + f * (.3203 + f * .2176))


def level(x):
    t = np.clip((np.sqrt(x) - 1) / 2, 0, 1)
    softness = .265 + .03 * t*t*(3-2*t)
    return np.maximum(0, .5*np.log2((x*softness**2 + .1225)/(.1225 + 1/12)))


def checks():
    x = np.geomspace(.01, 1e6, 1000001)
    a, b = level(x), level(.92*x)
    assert np.max(a-b) < .06015 and np.max(warp(a)-warp(b)) < .10559
    f = np.linspace(0, 1, 1000001)
    error = np.abs(warp(f) - (4**f-1)/3)
    assert error.max() < .00909
    print("raw, warped, cubic peak, location", max(a-b), max(warp(a)-warp(b)),
          error.max(), f[error.argmax()])
    # All 8-bit alpha bins plus a dense sweep across rounding transitions.
    a = np.linspace(0, 1, 262145, dtype="f")
    tex = demo.quantize_premul_srgb_1ulp(np.broadcast_to(a[:, None], (len(a), 4)))
    dec = demo.decode_premul_srgb_u8(tex)
    assert (dec[:, :3] <= dec[:, 3:]).all()


def pyramid(kind):
    # Four polynomial probes, evaluated without quantization or nonlinear clipping.
    y, x = np.mgrid[-128:128, -128:128] + .5
    a = np.stack([x, y, x*x, y*y], -1)
    out = [a]
    w = demo.mitchell_weight(np.arange(4)-1.5).astype(float)
    w /= w.sum()
    if kind == "box":
        w = [0, .5, .5, 0]
    for _ in range(5):
        for axis in (0, 1):
            j = np.arange(0, a.shape[axis], 2)
            a = sum(c*np.take(a, j+i-1, axis, mode="clip") for i, c in enumerate(w))
        out.append(a)
    return out


def run():
    checks()
    rows = []
    for kind in ("box", "mitchell"):
        pyr = pyramid(kind)
        for minor, ratio in [(1, 1), (2, 1), (4, 1), (6, 1), (4, 2), (4, 4)]:
            for angle in (0, 30, 45):
                t = np.deg2rad(angle)
                x, y = np.indices((16, 16)).reshape(2, -1)/16
                c, s = np.cos(t)*minor/256, np.sin(t)*minor/256
                j = [np.full_like(x, v) for v in (ratio*c, -s, ratio*s, c)]
                mx, my, xx, yy = demo.eval_ewa(pyr, .5+x/256, .5+y/256, *j, clip_output=False).T
                assert np.max(np.abs(mx-x)+np.abs(my-y)) < 1e-4
                trace = xx + yy - mx**2 - my**2
                rows.append(dict(kernel=kind, minor=minor, ratio=ratio, angle=angle,
                                 min_trace=trace.min(), mean_trace=trace.mean(),
                                 max_trace=trace.max(), proxy_per_axis=4**level(minor**2)/12))
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    write(folder, "moments", rows)


if __name__ == "__main__":
    run()
