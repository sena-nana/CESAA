"""CPU regression tests for the independent-process timing analysis."""
import copy
import unittest

from summarize_alpha_isolated import summarize


def fixture():
    rows = []
    for block in range(2):
        for position in range(4):
            variant = ('baseline', 'alpha50', 'alpha50', 'baseline')[position]
            if block % 2:
                variant = 'alpha50' if variant == 'baseline' else 'baseline'
            for sample in range(4):
                rows.append(dict(api='D3D12', group='b', scene='B0', block=block,
                                 position=position, variant=variant, run=f'{block}_{position}',
                                 sample=sample, total_us=100 if variant == 'baseline' else 110))
    return rows


class TimingValidation(unittest.TestCase):
    def test_abba_and_baab(self):
        result = summarize(fixture(), 4, 2)
        self.assertEqual(len(result['pairs']), 4)
        self.assertEqual([p['order'] for p in result['pairs']], ['AB', 'BA', 'BA', 'AB'])
        self.assertAlmostEqual(result['groups'][0]['ratio'], 1.1)
        self.assertAlmostEqual(result['scenes'][0]['delta_us'], 10)

    def test_incomplete_and_duplicate_samples(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            summarize(rows[:-1], 4, 2)
        rows[-1]['sample'] = 0
        with self.assertRaises(ValueError):
            summarize(rows, 4, 2)

    def test_incomplete_blocks(self):
        with self.assertRaises(ValueError):
            summarize([r for r in fixture() if r['block'] == 0], 4, 2)

    def test_invalid_timestamps(self):
        for value in (float('nan'), float('inf'), 0, -1):
            rows = fixture()
            rows[0]['total_us'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize(rows, 4, 2)

    def test_mixed_methods_and_processes(self):
        for field, value in [('variant', 'alpha50'), ('run', 'unrelated')]:
            rows = copy.deepcopy(fixture())
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(rows, 4, 2)


if __name__ == '__main__':
    unittest.main()
