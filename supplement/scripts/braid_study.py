"""Score the last independent asset with no per-frame parameter selection."""
from pathlib import Path
import sys

import numpy as np

from compare_study import METHODS, examine, load, mse, read_timing, summarize_timing, write


def main(capture, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, samples = [], []
    for api in ("D3D12", "Vulkan"):
        previous = {}
        for frame in range(8):
            scene = f"B{frame}"
            folder = capture / scene
            ref = load(folder, "ref_1024")
            if api == "Vulkan":
                folder /= "vk"
            raw, arrays = read_timing(folder)
            samples.extend(dict(api=api, scene=scene, **r) for r in raw)
            measurements, residuals = examine(folder, ref)
            for m in METHODS:
                step = 1000*np.sqrt(mse(residuals[m], previous[m])) if frame else ""
                previous[m] = residuals[m]
                timing = summarize_timing(arrays, m)
                rows.append(dict(api=api, scene=scene, method=m, **measurements[m],
                                 **timing, within_5pct=int(abs(timing["ratio"]-1) <= .05),
                                 residual_step_x1000=step))
            print(api, scene, flush=True)
    write(out, "braid_samples", samples)
    write(out, "braid_summary", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
