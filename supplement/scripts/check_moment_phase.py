"""Independently audit the phase-aware second moment of the Mitchell mip probe."""
from pathlib import Path
import sys
import numpy as np

from quality_study import write
from moment_study import pyramid, warp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import cesaa_reference_demo as demo


def mip_variance(level):
    """Per-axis variance of the recursively downsampled Mitchell mip kernel."""
    weights = demo.mitchell_weight(np.array([-1.5, -0.5, 0.5, 1.5]))
    weights = weights / weights.sum()
    tap_variance = np.sum(weights * np.square([-1.5, -0.5, 0.5, 1.5]))
    return (4.0**level - 1.0) * tap_variance / 3.0


def phase_variance(coord, texels, level):
    scale = 2.0**level
    phase = np.mod(coord * (texels / scale) - 0.5, 1.0)
    return mip_variance(level) + phase * (1.0 - phase) * scale**2


def audit_trilinear_covariance():
    rng = np.random.default_rng(20261219)
    mip = pyramid("mitchell")
    count = 4096
    u, v = rng.uniform(0.35, 0.65, (2, count))
    lod = rng.uniform(0.0, 4.0, count)
    angle = rng.uniform(0.0, 2.0 * np.pi, count)
    axis = np.stack([np.cos(angle), np.sin(angle)], -1)
    probes = demo.sample_trilinear(mip, u, v, lod).astype(np.float64)
    # The separable kernel has diagonal covariance in texture axes.
    observed = probes[:, 2:4] - probes[:, :2] ** 2
    l0 = np.floor(lod)
    blend = lod - l0
    predicted = np.stack([
        (1 - blend) * phase_variance(coord, 256, l0)
        + blend * phase_variance(coord, 256, l0 + 1)
        for coord in (u, v)
    ], -1)
    projected = (observed * axis**2).sum(-1)
    expected = (predicted * axis**2).sum(-1)
    error = np.abs(projected - expected)
    # Float32 trilinear output subtracts large squared means in this probe.
    assert error.max() < 0.001, error.max()
    wrong_fractional = np.stack([
        phase_variance(coord, 256, lod) for coord in (u, v)
    ], -1)
    wrong_error = np.abs(((wrong_fractional - predicted) * axis**2).sum(-1))
    assert wrong_error.max() > 1.0
    # Ensure a minor-axis projection differs from the required major-axis one.
    major = (predicted * axis**2).sum(-1)
    minor = (predicted * axis[:, ::-1]**2).sum(-1)
    assert np.max(np.abs(major - minor)) > 1.0
    return dict(samples=count, projected_max_abs_error=float(error.max()),
                legacy_fractional_max_error=float(wrong_error.max()),
                major_minor_max_difference=float(np.abs(major-minor).max()))


def audit():
    mip = pyramid("mitchell")
    rows = []
    for minor in (1, 2, 4, 6):
        for angle in (0, 30, 45):
            theta = np.deg2rad(angle)
            x, y = np.indices((16, 16)).reshape(2, -1) / 16.0
            c = np.full_like(x, np.cos(theta) * minor / 256.0)
            s = np.full_like(x, np.sin(theta) * minor / 256.0)
            u, v = 0.5 + x / 256.0, 0.5 + y / 256.0
            image_moments = demo.eval_ewa(
                mip, u, v, c, -s, s, c, clip_output=False
            )
            measured = (image_moments[:, 2] + image_moments[:, 3]
                        - image_moments[:, 0] ** 2 - image_moments[:, 1] ** 2)

            soft = np.clip((minor - 1.0) / 2.0, 0.0, 1.0)
            sigma = 0.265 + 0.030 * soft * soft * (3.0 - 2.0 * soft)
            lam = sigma**2 * minor**2
            raw_lod = max(0.5 * np.log2(max((lam + 0.35**2) /
                                                   (0.35**2 + 1.0 / 12.0), 1.0)), 0.0)
            raw_lod = min(raw_lod, np.log2(256.0))
            fraction = raw_lod - np.floor(raw_lod)
            effective_lod = min(np.floor(raw_lod) + warp(fraction), np.log2(256.0))
            level0 = int(np.floor(effective_lod))
            level1 = min(level0 + 1, int(np.log2(256.0)))
            blend = effective_lod - level0
            predicted = np.zeros_like(measured)
            for coord in (u, v):
                v0 = phase_variance(coord, 256.0, level0)
                v1 = phase_variance(coord, 256.0, level1)
                predicted += (1.0 - blend) * v0 + blend * v1
            error = np.abs(predicted - measured)
            rows.append(dict(
                kernel="mitchell", minor=minor, angle=angle,
                measured_mean=float(measured.mean()),
                predicted_mean=float(predicted.mean()),
                max_abs_error=float(error.max()),
                rmse=float(np.sqrt(np.mean(error**2))),
            ))
    if max(row["max_abs_error"] for row in rows) >= 1e-5:
        raise AssertionError("phase moment formula does not reproduce the polynomial probe")
    return rows


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    output.mkdir(parents=True, exist_ok=True)
    rows = audit()
    covariance = audit_trilinear_covariance()
    print(covariance)
    write(output, "moment_phase_covariance_audit", [covariance])
    write(output, "moment_phase_audit", rows)
    print(f"passed {len(rows)} configurations; max error="
          f"{max(row['max_abs_error'] for row in rows):.3g}")
