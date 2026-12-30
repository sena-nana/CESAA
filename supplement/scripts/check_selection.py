"""Check selection study tables against the independent quality_study outputs."""
import csv
import math
import sys
from pathlib import Path
from statistics import mean


def read(folder, name, keys):
    result = {}
    with (folder / (name + ".csv")).open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row.pop(k) for k in keys.split())
            values = {k: float(v) for k, v in row.items()}
            if key in result or not all(map(math.isfinite, values.values())):
                raise ValueError((name, key))
            result[key] = values
    return result


def check(folder):
    original = read(folder, "selection", "scene")
    rows = read(folder, "selection_loso", "scene reference seed method")
    summary = read(folder, "selection_summary", "scene method")
    if (len(original), len(rows), len(summary)) != (6, 465, 30):
        raise ValueError("Unexpected number of rows")
    for scene in ("S1", "S2", "S3", "S4", "S5", "S6"):
        old = original[scene,]
        refs = ["ref_1024", "jitter_17", "jitter_29", "jitter_43", "jitter_71"]
        if scene == "S6":
            refs.append("ref_4096")
        for method in ("baseline", "edge", "local", "lut", "bounded"):
            primary, jitter = [], []
            for ref in refs:
                for seed in ("0", "1", "2"):
                    key = scene, ref, seed, method
                    r = rows[key]
                    b = rows[scene, ref, seed, "baseline"]
                    k = old["selected"]
                    expected = dict(selected=k, oracle_db=b["oracle_db"],
                                    delta_db=r["psnr"] - b["psnr"],
                                    gap_db=b["oracle_db"] - r["psnr"],
                                    negative_pct=100*r["negative"]/k)
                    if method == "baseline":
                        expected.update(swaps=0)
                        if ref == "ref_1024":
                            expected.update(psnr=old["fixed"], oracle_db=old["oracle"],
                                            negative=old["worsened"])
                    if (r["gap_db"] < -1e-7 or not 0 <= r["missed_mass_pct"] <= 100
                            or (method == "bounded" and r["swaps"] > k//20)
                            or any(abs(r[f]-v) > 1e-7 for f, v in expected.items())):
                        raise ValueError(key)
                    if ref == "ref_1024":
                        primary.append(r)
                    elif ref.startswith("jitter"):
                        jitter.append(r["delta_db"])
            extrema = dict(jitter_min=min(jitter), jitter_max=max(jitter))
            for field, value in summary[scene, method].items():
                target = extrema[field] if field in extrema else mean(r[field] for r in primary)
                if abs(value-target) > 1e-7:
                    raise ValueError((scene, method, field))
    print("Verified 465 paired rows and 30 summaries against six baselines.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
