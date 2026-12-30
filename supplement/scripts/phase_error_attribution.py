"""Attribute paired phase-correction error changes by mask, alpha and edge."""
import csv
from pathlib import Path

import numpy as np

from quality_study import composite_over, load
from compare_study import read_mask


def main():
    pairs = [("S1", Path("target/phase-sweep-sh1/capture/S1"),
              Path("target/cesaa-final-selector-repeat1/S1"))]
    pairs.extend((f"B{i}", Path(f"target/phase-sweep-b1/capture/B{i}"),
                  Path(f"target/cesaa-braids-1797668063236/B{i}")) for i in range(8))
    rows, tops = [], []
    for scene, capture, archive in pairs:
        ref = load(archive, "ref_1024")
        ref_white, ref_black = composite_over(ref, 1.0), composite_over(ref, 0.0)
        alpha = ref[..., 3]
        edge = np.zeros(alpha.shape, np.float32)
        rw = ref_white
        edge[:, 1:] = np.maximum(edge[:, 1:], np.abs(np.diff(rw, axis=1)).max(-1))
        edge[1:, :] = np.maximum(edge[1:, :], np.abs(np.diff(rw, axis=0)).max(-1))
        for api, folder in (("D3D12", capture), ("Vulkan", capture / "vk")):
            base = load(folder, "baseline")
            base_mask = read_mask(folder, "baseline")
            for variant, key in (("full", "exact"), ("low", "compact")):
                image, mask = load(folder, key), read_mask(folder, key)
                regions = {
                    "all": np.ones(alpha.shape, bool), "old_selected": base_mask,
                    "old_unselected": ~base_mask, "lost": base_mask & ~mask,
                    "added": ~base_mask & mask, "shared": base_mask & mask,
                    "stable_unselected": ~base_mask & ~mask,
                    "alpha_transparent": alpha < .01,
                    "alpha_partial": (alpha >= .01) & (alpha < .9),
                    "alpha_opaque": alpha >= .9, "edge": edge > .02,
                    "flat": edge <= .02,
                }
                for bg, target in ((0, ref_black), (1, ref_white)):
                    b, y = composite_over(base, float(bg)), composite_over(image, float(bg))
                    delta = ((b-target)**2 - (y-target)**2).mean(-1)
                    for region, selected in regions.items():
                        count = int(selected.sum())
                        rows.append(dict(scene=scene, api=api, variant=variant, bg=bg,
                            region=region, pixels=count, delta_sse=float(delta[selected].sum()),
                            mean_delta=float(delta[selected].mean()) if count else 0,
                            positive_fraction=float((delta[selected] > 0).mean()) if count else 0))
                    indexes = np.argpartition(delta.ravel(), -20)[-20:]
                    for index in indexes:
                        yy, xx = np.unravel_index(index, delta.shape)
                        tops.append(dict(scene=scene, api=api, variant=variant, bg=bg,
                            y=yy, x=xx, delta=float(delta[yy, xx]), alpha=float(alpha[yy, xx]),
                            baseline_mask=int(base_mask[yy, xx]), variant_mask=int(mask[yy, xx]),
                            edge=float(edge[yy, xx])))
    out = Path("paper/supplement/results")
    for name, data in (("phase_error_regions.csv", rows), ("phase_error_top_pixels.csv", tops)):
        with (out/name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    print(f"wrote {len(rows)} region rows and {len(tops)} top-pixel rows")
    for row in rows:
        if row["region"] == "all" and row["bg"] == 0 and row["variant"] == "full":
            print(row)


if __name__ == "__main__":
    main()
