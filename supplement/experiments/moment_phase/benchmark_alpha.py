"""Run one fixed alpha50/baseline variant per process, in AB/BA order.

Uses generated run_alpha.py hosts and captures. Does not change production files.
Inputs and masks must reproduce the source capture bitwise. Image differences
up to 2^-11 are recorded explicitly for the timestamp validity audit.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return source.replace(old, new)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, work, warmup, samples):
    host = work / 'd3d12_demo'
    shutil.copytree(source / 'd3d12_demo', host)
    shutil.copytree(source / 'shaders', work / 'shaders')
    s = (host / 'scenes_s2_s5.h').read_text()
    for mode in (3, 12, 13, 14):
        assert f'#define PHASE_MODE {mode}\\n' in s
    shader = (work / 'shaders/ewa_sampling.hlsl').read_text()
    assert 'if (ellRaw > 0.0f && probeAlpha < 0.5f)' in shader
    assert 'float savedVariance = var1D;' in shader
    assert 'alphaProbe' in s and 'uTint.a' in s
    s = replace_once(s, '        reference(8, 0);', '        // References are audited from source captures, outside this benchmark.')
    total = warmup + samples
    s = replace_once(s, 'const int methods = 5;', 'const int methods = 1;')
    s = replace_once(s, '-52*methods', f'-{total}*methods')
    s = replace_once(s, 'passIter < 24', 'passIter < 0')
    s = replace_once(s, 'passIter + 52*methods', f'passIter + {total}*methods')
    s = replace_once(s, 'int method = paired ? trial % methods : 0;',
                     'int method = std::atoi(std::getenv("CESAA_BENCH_METHOD"));')
    s = replace_once(s, 'if (paired && compare) method = (method + cycle) % methods;\n            else if (paired && cycle % 2) method = 1-method;', '')
    s = replace_once(s, 'cycle >= 12', f'cycle >= {warmup}')
    s = replace_once(s, 'cycle == 51', f'cycle == {total-1}')
    s = replace_once(s, 'std::to_string(cycle-12)', f'std::to_string(cycle-{warmup})')
    marker = '        auto Med = [](std::vector<double> v)'
    s = replace_once(s, marker, '        continue; // Only the timestamp experiment and its final image are needed.\n' + marker)
    s = replace_once(s, 'WaitForSingleObject(fenceEvt, INFINITE);',
                     'if (WaitForSingleObject(fenceEvt, 60000) != WAIT_OBJECT_0) throw std::runtime_error("GPU wait timed out");')
    (host / 'scenes_s2_s5.h').write_text(s)
    p = host / 'main.cpp'
    s = p.read_text()
    marker = '    std::string ewaSrc      = LoadText(shaderDir / "ewa_sampling.hlsl");'
    s = replace_once(s, marker, '''    CheckHr(cmd->Close(), "Close initial command list");
    cesaa_ext::RunExtendedSuite(
        dev.Get(), queue.Get(), cmd.Get(), alloc.Get(), fence.Get(), fenceEvent,
        fenceVal, gpuFreq, shaderDir, compiler.Get(), utils.Get(), incHandler.Get());
    return 0;
''' + marker)
    p.write_text(s)
    p = host / 'vk_study.cpp'
    s = p.read_text().replace('#include <cstring>', '#include <cstring>\n#include <cstdlib>')
    s = replace_once(s, 'cycle < 53', f'cycle < {total}')
    s = replace_once(s, 'slot < (cycle == 52 ? 1 : 5)', 'slot < 1')
    s = replace_once(s, 'int method = cycle == 52 ? 10 : (slot + cycle) % 5;',
                     'int method = std::atoi(std::getenv("CESAA_BENCH_METHOD"));')
    s = s.replace('cycle >= 51', f'cycle == {total-1}')
    s = replace_once(s, 'cycle >= 12 && cycle < 52', f'cycle >= {warmup}')
    s = replace_once(s, 'cycle - 12', f'cycle - {warmup}')
    p.write_text(s)
    return host


def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--vcvars', type=Path, required=True)
    parser.add_argument('--include', type=Path, required=True)
    parser.add_argument('--compiler-dir', type=Path, required=True)
    parser.add_argument('--group', nargs=2, action='append', metavar=('NAME', 'GENERATED_ROOT'), required=True)
    parser.add_argument('--mark-poses', type=Path)
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--samples', type=int, default=200)
    parser.add_argument('--resume', action='store_true', help='Validate and reuse completed per-process capture files')
    args = parser.parse_args()
    if args.blocks < 1 or args.warmup < 12 or args.samples < 40:
        parser.error('Require blocks >= 1, warmup >= 12, samples >= 40')
    source, work = args.source.resolve(), args.work.resolve()
    args.results = args.results.resolve()
    work.mkdir(parents=True, exist_ok=args.resume)
    config = dict(source=str(source), warmup=args.warmup, samples=args.samples, blocks=args.blocks,
                  groups=args.group, compiler_dir=str(args.compiler_dir.resolve()),
                  mark_poses=str(args.mark_poses.resolve()) if args.mark_poses else None)
    config_path = work / 'benchmark_config.json'
    if args.resume and config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Resume configuration differs from the original experiment')
    elif not args.resume:
        config_path.write_text(json.dumps(config, indent=2))
    args.results.mkdir(parents=True, exist_ok=True)
    host = work / 'd3d12_demo' if args.resume else prepare(source, work, args.warmup, args.samples)
    groups = {name: Path(path).resolve() for name, path in args.group}
    if set(groups) - {'sh', 'b', 'mark'}:
        parser.error('Supported groups are sh, b, mark')
    if 'mark' in groups and args.mark_poses is None:
        parser.error('Mark group requires --mark-poses')
    # Generated shader inputs must agree across families before any replay.
    for root in groups.values():
        for original in (source / 'shaders').glob('*.hlsl'):
            if digest(original) != digest(root / 'shaders' / original.name):
                raise ValueError(f'Shader mismatch: {root}/{original.name}')
    build = work / 'build_benchmark.bat'
    build.write_text(f'''@echo off
call "{args.vcvars.resolve()}" >nul || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /W3 /Fo"{work}/dx.obj" /Fe"{work}/dx.exe" "{host}/main.cpp" d3d12.lib dxgi.lib dxcompiler.lib || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /W3 /I"{args.include.resolve()}" /Fo"{work}/vk.obj" /Fe"{work}/vk.exe" "{host}/vk_study.cpp" "{source}/capture/spv/vulkan.lib" || exit /b 1
''')
    if not args.resume:
        subprocess.run([str(build)], check=True, timeout=180, cwd=work)
    compiler_dir = args.compiler_dir.resolve()
    for filename in ('dxcompiler.dll', 'dxil.dll'):
        shutil.copy2(compiler_dir / filename, work / filename)
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith(('CESAA_', 'ALPHA_'))}
    rows, audits, runs = [], [], []
    for api in ('D3D12', 'Vulkan'):
        for group, root in groups.items():
            scenes = sorted(p.name for p in (root / 'capture').iterdir() if (p / 'scene.bin').exists())
            for block in range(args.blocks):
                # Alternate which variant occupies the outer positions between blocks.
                order = (0, 2, 2, 0) if block % 2 == 0 else (2, 0, 0, 2)
                for position, method in enumerate(order):
                    label = 'baseline' if method == 0 else 'compact'
                    run_id = f'{api}_{group}_{block}_{position}_{label}'
                    capture = work / run_id
                    existing = capture.exists()
                    if existing and not args.resume:
                        raise FileExistsError(capture)
                    capture.mkdir(exist_ok=args.resume)
                    env = dict(clean_env, CESAA_COMPARE='1', CESAA_CAPTURE=str(capture), CESAA_BENCH_METHOD=str(method))
                    if group == 'b':
                        env['CESAA_BRAIDS'] = '1'
                    elif group == 'mark':
                        env['CESAA_MARK_POSES'] = str(args.mark_poses.resolve())
                    if api == 'D3D12':
                        command = [str(work / 'dx.exe'), str(work / 'shaders')]
                    else:
                        if not existing:
                            (capture / 'spv').mkdir()
                            for p in (root / 'capture/spv').glob('*.spv'):
                                os.link(p, capture / 'spv' / p.name)
                            for scene in scenes:
                                (capture / scene).mkdir()
                                os.link(root / 'capture' / scene / 'scene.bin', capture / scene / 'scene.bin')
                        command = [str(work / 'vk.exe'), str(capture)]
                    if not existing:
                        with (capture / 'host.log').open('w') as log:
                            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
                    for scene in scenes:
                        original = root / 'capture' / scene
                        current = capture / scene
                        for filename in ['scene.bin']:
                            actual, expected = digest(current / filename), digest(original / filename)
                            if actual != expected:
                                raise ValueError(f'Input mismatch: {run_id}/{scene}/{filename}')
                            audits.append(dict(run=run_id, scene=scene, file=filename, sha256=actual, equal=True, changed_values=0, max_abs=0.0))
                        if api == 'Vulkan':
                            original, current = original / 'vk', current / 'vk'
                        for filename in (label + '.f16', label + '.u8'):
                            actual, expected = digest(current / filename), digest(original / filename)
                            changed, maximum = 0, 0.0
                            if actual != expected:
                                if not filename.endswith('.f16'):
                                    raise ValueError(f'Mask mismatch: {run_id}/{scene}/{filename}')
                                a = np.fromfile(current / filename, '<f2').astype('f')
                                b = np.fromfile(original / filename, '<f2').astype('f')
                                changed = int(np.sum(a != b))
                                maximum = float(np.max(np.abs(a-b)))
                                if not np.isfinite(a).all() or maximum > 2**-11:
                                    raise ValueError(f'Image mismatch exceeds half-float tolerance: {run_id}/{scene}/{filename}: {maximum}')
                            audits.append(dict(run=run_id, scene=scene, file=filename, sha256=actual, equal=actual == expected, changed_values=changed, max_abs=maximum))
                        data = list(csv.DictReader((current / 'compare.csv').open()))
                        if len(data) != args.samples or {r['method'] for r in data} != {label}:
                            raise ValueError(f'Invalid timing rows: {run_id}/{scene}')
                        if [int(r['pair']) for r in data] != list(range(args.samples)):
                            raise ValueError(f'Invalid timing indices: {run_id}/{scene}')
                        for row in data:
                            value = float(row['total_ms']) * 1000
                            if not np.isfinite(value) or value <= 0:
                                raise ValueError(f'Invalid timestamp: {run_id}/{scene}')
                            rows.append(dict(api=api, group=group, block=block, position=position, run=run_id,
                                             scene=scene, variant='baseline' if method == 0 else 'alpha50',
                                             sample=int(row['pair']), total_us=value))
                    runs.append(dict(run=run_id, api=api, group=group, block=block, position=position, method=method, command=command, scenes=scenes))
                    write_csv(args.results / 'phase_alpha_isolated_samples.csv', rows)
                    write_csv(args.results / 'phase_alpha_isolated_audit.csv', audits)
                    (args.results / 'phase_alpha_isolated_manifest.json').write_text(json.dumps(dict(
                        warmup=args.warmup, samples=args.samples, blocks=args.blocks,
                        source=str(source), work=str(work),
                        compiler_dir=str(compiler_dir),
                        input_sha256={str(path): digest(path) for path in [
                            work / 'd3d12_demo/main.cpp', work / 'd3d12_demo/scenes_s2_s5.h',
                            work / 'd3d12_demo/vk_study.cpp', work / 'dx.exe', work / 'vk.exe',
                            work / 'dxcompiler.dll', work / 'dxil.dll']},
                        shader_sha256=digest(work / 'shaders/ewa_sampling.hlsl'), runs=runs), indent=2))
                    print(f'{run_id}: {len(scenes)} scenes verified', flush=True)


if __name__ == '__main__':
    main()
