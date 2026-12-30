"""Independent scalar features and frozen CPU/GPU mask checks for R8."""
import argparse
import json
from pathlib import Path
import unittest

import numpy as np

from compare_study import load, read_mask, tiles, read_timing, summarize_timing
from gain_model import predict
from gain_model_context import context, shader
from gain_model_robust import choose
from quality_study import composite_over, db, mse, write


def scalar_features(image, old, y, x):
    h, w = old.shape

    def tap(dy, dx):
        return image[min(max(y+dy, 0), h-1), min(max(x+dx, 0), w-1)]

    c = tap(0, 0)
    f = [float(old[y, x]), c[3], *c[:3]]
    for dy, dx in ((0, 1), (0, 2), (1, 0), (2, 0), (1, 1), (1, -1)):
        delta = np.abs(tap(dy, dx)-c)
        f.extend((max(delta), delta[3]))
    for radius in (1, 2, 3):
        curve = np.maximum(abs(tap(-radius, 0)+tap(radius, 0)-2*c),
                           abs(tap(0, -radius)+tap(0, radius)-2*c))
        f.extend((max(curve), curve[3]))
    luminance = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx or dy:
                q = tap(dy, dx)
                luminance.append(.2126*q[0]+.7152*q[1]+.0722*q[2])
    mean = sum(luminance)/24
    deviation = np.sqrt(max(sum(v*v for v in luminance)/24-mean*mean, 0))
    return np.array(f+[mean, deviation, max(luminance), min(luminance)])


class FeatureTests(unittest.TestCase):
    def test_scalar_features_and_clamped_borders(self):
        rng = np.random.default_rng(17)
        image = rng.uniform(-.1, 1.5, (7, 9, 4)).astype('f')
        old = rng.random((7, 9)) > .6
        vectorized = context(image, old)
        for y in range(7):
            for x in range(9):
                expected = scalar_features(image, old, y, x)
                np.testing.assert_allclose(vectorized[y, x], expected, atol=2e-6)
                np.testing.assert_array_equal(
                    np.clip(np.rint(vectorized[y, x]*256), -511, 511),
                    np.clip(np.rint(expected*256), -511, 511))

    def test_reject_feature_tensor(self):
        with self.assertRaises(ValueError):
            context(np.zeros((3, 4, 10)), np.zeros((3, 4), bool))

    def test_stable_later_lane_ties_and_empty_full_tiles(self):
        old = np.zeros((720, 1280), bool)
        old[0, :3] = True
        old[:16, 16:32] = True
        mask = choose(old, np.zeros_like(old, dtype='f'))
        np.testing.assert_array_equal(tiles(mask), tiles(old))
        expected = np.zeros((16, 16), bool)
        expected[-1, -3:] = True
        np.testing.assert_array_equal(mask[:16, :16], expected)

    def test_psnr_gain_sign(self):
        self.assertGreater(db(.01)-db(.1), 0)


def audit(root, model_path, out):
    model = json.loads(model_path.read_text())
    declaration = 'float GainContext(float f[27]) { return '+shader(model)+'; }'
    if declaration not in (root/'spv/score.hlsl').read_text():
        raise ValueError('Captured shader does not contain the frozen model')
    rows = []
    for scene in sorted(p for p in root.iterdir() if (p/'ref_1024.f16').exists()):
        reference = load(scene, 'ref_1024')
        for api in ('D3D12', 'Vulkan'):
            folder = scene/'vk' if api == 'Vulkan' else scene
            old = read_mask(folder, 'baseline')
            p1 = load(folder, 'p1')
            full = load(folder, 'full' if api == 'Vulkan' else 'aniso8')
            features = context(p1, old)
            quantized = np.clip(np.rint(features.reshape(-1, 27).T*256), -511, 511).astype('i')
            scores = predict(model, quantized).reshape(old.shape)
            expected = choose(old, scores)
            tile = read_mask(folder, 'tile')
            hist = read_mask(folder, 'hist')
            np.testing.assert_array_equal(tiles(tile), tiles(old))
            np.testing.assert_array_equal(tiles(hist), tiles(old))
            np.testing.assert_array_equal(tile, hist)
            np.testing.assert_array_equal(tile, expected)
            baseline = load(folder, 'baseline')
            np.testing.assert_array_equal(load(folder, 'tile'), load(folder, 'hist'))
            _, times = read_timing(folder)
            for method in ('tile', 'hist'):
                image = load(folder, method)
                substitution = np.where(expected[..., None], full, p1)
                max_difference = float(np.max(np.abs(image-substitution)))
                np.testing.assert_array_equal(image[~expected], p1[~expected])
                deltas = []
                for bg in (0, .25, .5, .75, 1):
                    target = composite_over(reference, bg)
                    deltas.append(db(mse(composite_over(image, bg), target))-
                                  db(mse(composite_over(baseline, bg), target)))
                rows.append(dict(scene=scene.name, api=api, method=method,
                                 selected=int(expected.sum()), tile_budgets=tiles(old).size,
                                 cpu_mask_mismatch=0, mean_gain=float(np.mean(deltas)),
                                 worst_gain=float(min(deltas)), white_gain=float(deltas[-1]),
                                 black_gain=float(deltas[0]), substitution_max=max_difference,
                                 baseline_substitution_max=float(np.max(np.abs(
                                     baseline-np.where(old[..., None], full, p1)))),
                                 common_selected_max=float(np.max(np.abs(
                                     image[expected & old]-baseline[expected & old]), initial=0)),
                                 **summarize_timing(times, method)))
            print(scene.name, api, 'CPU/GPU masks and tile budgets agree', flush=True)
    if not rows:
        raise ValueError('No captured scenes')
    out.mkdir(parents=True, exist_ok=True)
    write(out, 'context_gpu_audit', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FeatureTests)
    result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.gpu:
        if not args.model or not args.out:
            parser.error('--gpu requires --model and --out')
        audit(args.gpu, args.model, args.out)
