"""Build an isolated D3D12 study using the supplement host. Requires Windows."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
supp = here.parents[1]
root = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
assert mode in ('original', 'paired', 'box')
host = root / 'd3d12_demo'
host.mkdir(parents=True, exist_ok=False)
for name in ('main.cpp', 'study_scenes.h', 'build.bat'):
    shutil.copy2(supp / 'd3d12_demo' / name, host / name)
shutil.copytree(supp / 'shaders', root / 'shaders')
shader = (here / 'ewa_sampling.hlsl').read_text()
s = (supp / 'd3d12_demo/scenes_s2_s5.h').read_text()


def replace(old, new):
    global s
    if s.count(old) != 1:
        raise ValueError(old)
    s = s.replace(old, new)


names = ['moment_exact', 'moment_lod_only', 'moment_residual_only', 'moment_both']
if mode != 'original':
    names.extend(['fixed_step', 'short_axis', 'no_r2', 'legacy_interp'])
    shader = shader.replace('|| uStudy == 8.0f)', '|| uStudy == 8.0f || uStudy == 9.0f || uStudy == 10.0f || uStudy == 11.0f || uStudy == 12.0f)')
    shader = shader.replace('uStudy == 6.0f ? oldRaw', '(uStudy == 6.0f || uStudy == 9.0f) ? oldRaw')
    shader = shader.replace('plan.effLod, eMax);', '''plan.effLod, uStudy == 10.0f || uStudy == 12.0f ? float2(-eMax.y, eMax.x) : eMax);''')
    shader = shader.replace('float var1D = max(targetMajor', '''if (uStudy == 11.0f || uStudy == 12.0f) targetMajor = lamMax;
    float var1D = max(targetMajor''')
    replace('const bool tileStudy = compare || GetEnvironmentVariableA("CESAA_TILE", nullptr, 0) != 0;', 'const bool tileStudy = true;')
    replace('const bool tile = method == 1 || method == 2;', 'const bool tile = false;')
    replace('"baseline","tile","hist"', '"baseline","residual","hist"')
    replace('if (paired && saveImg && (compare || tile))', 'if (paired && saveImg)')
    replace('DrawWithMasks(psoP1, rtvOut, &rtvMrt, nullptr, 1, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f);',
            'DrawWithMasks(psoP1, rtvOut, &rtvMrt, nullptr, 1, 0, 0, 0, 0, 1, 0, 0, method == 1 ? 7.0f : 0.0f);')
    replace('const int frame = !compare && si > 5 ? si - 5 : 0;', 'const int frame = 0;')
    replace('const bool fresh = compare && si >= 6;', 'const bool fresh = si >= 6;')
    replace('markStudy ? 24 : braids ? 16 : 0', '4' if mode == 'box' else '0')
    replace('markStudy ? 32 : braids ? 24 : compare ? 16 : tileStudy ? 13 : 6', '5' if mode == 'box' else '16')
    # The 1024-spp reference and all base inputs are checked against archived runs.
    s = s[:s.index('        if (frame || compare) {')] + s[s.index('        reference(8, 0);'):]
    if mode == 'box':
        replace('MitchellWeight(sy - cy)', 'std::abs(sy - cy) < 1.0f ? 0.5f : 0.0f')
        replace('MitchellWeight(sx - cx)', 'std::abs(sx - cx) < 1.0f ? 0.5f : 0.0f')
        shader = shader.replace('(scale2 - 1.0f) / 27.0f', '(scale2 - 1.0f) / 12.0f')
anchor = '{"linear_lod", 1, 0, 0, 1, false},'
replace(anchor, anchor + ''.join(' {"%s", 1, 0, 0, %d, false},' % (n, j) for j, n in enumerate(names, 5)))
(root / 'shaders/ewa_sampling.hlsl').write_text(shader)
(host / 'scenes_s2_s5.h').write_text(s)
env = {k: v for k, v in os.environ.items() if not k.startswith('CESAA_')}
env['CESAA_CAPTURE'] = str(root / 'capture')
subprocess.run([str(host / 'build.bat'), str(root / 'out')], env=env, check=True)
