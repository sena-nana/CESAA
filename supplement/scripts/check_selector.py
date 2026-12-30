"""Reconstruct frozen policies from published samples and audit all joins."""
import csv
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
from quality_study import write


def frozen_tables(raw, quality):
    groups = defaultdict(list)
    values = defaultdict(list)
    for row in raw:
        key = row["api"], row["scene"], row["method"]
        groups[key].append((int(row["run"]), int(row["pair"]), 1000*float(row["total_ms"])))
    for row in quality:
        values[row["api"], row["scene"], row["method"]].append(row)
    times = {k: np.array([v for _, _, v in sorted(g)]) for k, g in groups.items()}
    candidates = ["a32", "a48", "a64", "a80", "a96", "a128", "a192"]
    frozen, transfer = [], []
    for api in ("D3D12", "Vulkan"):
        def choose(scenes):
            def train(m):
                return np.median(np.concatenate([times[api, s, m][:20] for s in scenes]))
            return min(candidates, key=lambda m: abs(train(m)-train("baseline")))

        def result(scene, method):
            a = times[api, scene, method][20:]
            b = times[api, scene, "baseline"][20:]
            ratio = np.median(a)/np.median(b)
            data = values[api, scene, method]
            means = {k: np.mean([float(r[k]) for r in data])
                     for k in data[0] if k not in ("api", "scene", "method", "run")}
            return dict(api=api, scene=scene, method=method, observations=len(a),
                        baseline_us=np.median(b), heldout_median_us=np.median(a),
                        heldout_p95_us=np.percentile(a, 95), paired_delta_us=np.median(a-b),
                        ratio=ratio, within_5pct=int(abs(ratio-1) <= .05), **means)
        for scene in sorted({r["scene"] for r in raw if r["api"] == api}):
            frozen.append(result(scene, choose([scene])))
        chosen = choose([f"H3_f{i}" for i in range(4)])
        for i in range(4, 8):
            transfer.append(result(f"H3_f{i}", chosen))
    return frozen, transfer


def verify(folder, rebuild=False):
    def read(name):
        with (folder / ("selector_"+name+".csv")).open(newline="") as f:
            return list(csv.DictReader(f))
    raw, quality = read("samples"), read("quality")
    timings = read("timings")
    def key(r):
        return r["run"], r["api"], r["scene"], r["method"]
    runs = len({r["run"] for r in raw})
    groups = defaultdict(dict)
    for r in raw:
        groups[key(r)][int(r["pair"])] = 1000 * float(r["total_ms"])
    q = {key(r): r for r in quality}
    if (len(raw) != runs*12800 or len(groups) != runs*320 or len(q) != runs*320
            or len(quality) != len(q) or len(timings) != len(q)):
        raise ValueError("Incomplete data")
    for row in timings:
        k = key(row)
        times = np.array([groups[k][i] for i in range(40)])
        for f, val in (("train_us", np.median(times[:20])), ("test_us", np.median(times[20:])),
                       ("test_p95_us", np.percentile(times[20:], 95))):
            if abs(float(row[f])-val) > 1e-6:
                raise ValueError((k, f))
        base = q[k[:3]+("baseline",)]
        if abs(float(q[k]["psnr"])-float(base["psnr"])-float(q[k]["delta_db"])) > 1e-6:
            raise ValueError(k)
        if k[-1] in ("hist", "tile") and q[k]["selected"] != base["selected"]:
            raise ValueError(k)
    for name, rows in zip(("frozen", "frozen_transfer"), frozen_tables(raw, quality)):
        if rebuild:
            write(folder, "selector_"+name, rows)
        saved = read(name)
        if len(saved) != len(rows):
            raise ValueError(name)
        for row, expected in zip(saved, rows):
            for k, v in expected.items():
                if (row[k] != v if isinstance(v, str) else abs(float(row[k])-v) > 1e-6):
                    raise ValueError((name, k))
    for name, count in (("matched",32),("transfer",8),("temporal",140)):
        data = read(name)
        if len(data) != count*runs:
            raise ValueError(name)
        for row in data:
            if name != "temporal" and row["psnr"] != q[key(row)]["psnr"]:
                raise ValueError(key(row))
    print(f"Verified {len(raw)} samples, {len(q)} images, frozen policies and transfer joins.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), "--rebuild" in sys.argv)
