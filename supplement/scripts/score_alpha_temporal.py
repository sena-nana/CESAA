"""Measure consecutive screen-space residual changes on the alpha50 sequences."""
import argparse
import csv
from pathlib import Path

import numpy as np

from quality_study import composite_over, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', nargs=4, action='append', required=True,
                        metavar=('NAME', 'CAPTURE', 'ARCHIVE', 'PREFIX'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for name, capture, archive, prefix in args.sequence:
        capture, archive = Path(capture), Path(archive)
        previous = {}
        for frame in range(8):
            scene = f'{prefix}{frame}'
            src = capture / scene
            for filename in ('scene.bin', 'ref_64.f16'):
                if (src / filename).read_bytes() != (archive / scene / filename).read_bytes():
                    raise ValueError(f'Unmatched temporal input {scene}/{filename}')
            reference = load(archive / scene, 'ref_1024')
            for api, folder in [('D3D12', src), ('Vulkan', src / 'vk')]:
                for variant, filename in [('baseline', 'baseline'), ('full', 'exact'), ('alpha50', 'compact'), ('alpha90', 'mean')]:
                    image = load(folder, filename)
                    for background in (0., 1.):
                        residual = (composite_over(image, background).astype('d')
                                    - composite_over(reference, background).astype('d'))
                        key = api, variant, background
                        if frame:
                            step = 1000 * np.sqrt(np.mean((residual - previous[key])**2))
                            rows.append(dict(sequence=name, api=api, frame=frame, background=background,
                                             variant=variant, error_step_rmse_x1000=float(step)))
                        previous[key] = residual
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for sequence, api, background in sorted({(r['sequence'], r['api'], r['background']) for r in rows}):
        print(sequence, api, background, {
            variant: round(float(np.mean([r['error_step_rmse_x1000'] for r in rows
                                          if (r['sequence'], r['api'], r['background'], r['variant'])
                                          == (sequence, api, background, variant)])), 8)
            for variant in ('baseline', 'full', 'alpha50', 'alpha90')})


if __name__ == '__main__':
    main()
