"""Summarize fixed-variant process replays without treating GPU samples as independent runs."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


def summarize(rows, samples, blocks):
    grouped = defaultdict(list)
    for row in rows:
        key = (row['api'], row['group'], row['scene'], int(row['block']), int(row['position']))
        grouped[key].append(row)
    runs = []
    for (api, group, scene, block, position), values in sorted(grouped.items()):
        expected_variant = ('baseline', 'alpha50', 'alpha50', 'baseline')[position]
        if block % 2:
            expected_variant = 'alpha50' if expected_variant == 'baseline' else 'baseline'
        if {row['variant'] for row in values} != {expected_variant}:
            raise ValueError('Process contains mixed or incorrectly ordered variants')
        if len({row['run'] for row in values}) != 1:
            raise ValueError('Multiple processes assigned to one run position')
        if len(values) != samples or {int(row['sample']) for row in values} != set(range(samples)):
            raise ValueError('Missing or duplicate GPU timestamp samples')
        timings = np.array([float(row['total_us']) for row in values])
        if not np.isfinite(timings).all() or np.any(timings <= 0):
            raise ValueError('Invalid GPU timestamp')
        runs.append(dict(api=api, group=group, scene=scene, block=block, position=position,
                         run=values[0]['run'], variant=expected_variant,
                         median_us=float(np.median(timings)), p95_us=float(np.percentile(timings, 95)),
                         p99_us=float(np.percentile(timings, 99))))
    scene_runs = defaultdict(dict)
    for row in runs:
        scene_runs[row['api'], row['group'], row['scene']][row['block'], row['position']] = row
    paired, scenes = [], []
    for (api, group, scene), index in sorted(scene_runs.items()):
        if set(index) != {(b, p) for b in range(blocks) for p in range(4)}:
            raise ValueError('Incomplete AB/BA process blocks')
        pairs = []
        for block in range(blocks):
            for pair in range(2):
                first, second = [index[block, pair * 2 + i] for i in range(2)]
                base, candidate = (first, second) if first['variant'] == 'baseline' else (second, first)
                row = dict(api=api, group=group, scene=scene, block=block, pair=pair,
                           order='AB' if first['variant'] == 'baseline' else 'BA',
                           baseline_us=base['median_us'], alpha50_us=candidate['median_us'],
                           ratio=candidate['median_us']/base['median_us'],
                           delta_us=candidate['median_us']-base['median_us'])
                paired.append(row)
                pairs.append(row)
        scenes.append(dict(api=api, group=group, scene=scene, process_pairs=len(pairs),
                           baseline_us=float(np.mean([r['baseline_us'] for r in pairs])),
                           alpha50_us=float(np.mean([r['alpha50_us'] for r in pairs])),
                           ratio=float(np.mean([r['ratio'] for r in pairs])),
                           ratio_min=float(min(r['ratio'] for r in pairs)),
                           ratio_max=float(max(r['ratio'] for r in pairs)),
                           delta_us=float(np.mean([r['delta_us'] for r in pairs]))))
    groups = []
    for api, group in sorted({(r['api'], r['group']) for r in scenes}):
        selection = [r for r in scenes if (r['api'], r['group']) == (api, group)]
        pair_means = [np.mean([r['ratio'] for r in paired if (r['api'], r['group'], r['block'], r['pair']) == (api, group, block, pair)])
                      for block in range(blocks) for pair in range(2)]
        groups.append(dict(api=api, group=group, scenes=len(selection),
                           ratio=float(np.mean([r['ratio'] for r in selection])),
                           pair_mean_min=float(min(pair_means)), pair_mean_max=float(max(pair_means)),
                           delta_us=float(np.mean([r['delta_us'] for r in selection]))))
    return dict(runs=runs, pairs=paired, scenes=scenes, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--samples', type=int, default=200)
    parser.add_argument('--blocks', type=int, default=2)
    args = parser.parse_args()
    with (args.results / 'phase_alpha_isolated_samples.csv').open() as f:
        rows = list(csv.DictReader(f))
    tables = summarize(rows, args.samples, args.blocks)
    if {(r['api'], r['group']) for r in tables['groups']} != {(a,g) for a in ('D3D12','Vulkan') for g in ('sh','b','mark')}:
        raise ValueError('Incomplete API/family coverage')
    if len(tables['scenes']) != 64:
        raise ValueError('Expected 32 inputs on each API')
    for name, rows in tables.items():
        with (args.results / f'phase_alpha_isolated_{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in tables['groups']:
        print(row)


if __name__ == '__main__':
    main()
