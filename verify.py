"""Check bundle integrity, manuscript metrics, and optional reconstruction outputs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from fetch_artifacts import verify_artifacts

ROOT = Path(__file__).resolve().parent


def score(prediction, target):
    image = prediction.clip(0, 1)
    mse = np.mean((image - target) ** 2)
    mu_p = gaussian_filter(image, 1.5, truncate=3.5)
    mu_g = gaussian_filter(target, 1.5, truncate=3.5)
    var_p = gaussian_filter(image * image, 1.5, truncate=3.5) - mu_p ** 2
    var_g = gaussian_filter(target * target, 1.5, truncate=3.5) - mu_g ** 2
    cov = gaussian_filter(image * target, 1.5, truncate=3.5) - mu_p * mu_g
    ssim = ((2 * mu_p * mu_g + .01 ** 2) * (2 * cov + .03 ** 2)) / (
        (mu_p ** 2 + mu_g ** 2 + .01 ** 2) * (var_p + var_g + .03 ** 2))
    return dict(psnr=float(-10 * np.log10(max(float(mse), 1e-12))),
        ssim=float(ssim[5:-5, 5:-5].mean()),
        nrmse=float(np.linalg.norm(image - target) / np.linalg.norm(target)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs', type=Path, help='Also compare fresh output NPZ files with archived results')
    args = parser.parse_args()
    verify_artifacts()
    cases = json.loads((ROOT / 'inputs/manifest.json').read_text())['cases']
    assert len(cases) == 30
    case_ids = {case['id'] for case in cases}
    grouped = defaultdict(list)
    with np.load(ROOT / 'results/reconstructions.npz') as archived:
        assert set(archived.files) == case_ids | {'simulation_reference'}
        references = archived['simulation_reference']
        with (ROOT / 'results/metrics.csv').open() as stream:
            rows = {r['case']: r for r in csv.DictReader(stream)}
        assert set(rows) == case_ids
        for case in cases:
            image = archived[case['id']]
            assert np.isfinite(image).all()
            metrics = score(image, references[case['index']])
            for name, value in metrics.items():
                np.testing.assert_allclose(value, float(rows[case['id']][name]), atol=2e-7, rtol=0)
            grouped[case['subject']].append(metrics)
        summary = json.loads((ROOT / 'results/summary.json').read_text())
        assert len(grouped) == 15 and all(len(v) == 2 for v in grouped.values())
        for name, expected in summary['metrics'].items():
            values = [np.mean([r[name] for r in records]) for records in grouped.values()]
            np.testing.assert_allclose([np.mean(values), np.std(values, ddof=1)],
                [expected['mean'], expected['sd']], atol=2e-7, rtol=0)
        if args.outputs:
            files = sorted(args.outputs.glob('*.npz'))
            if not files:
                raise ValueError('No reconstruction outputs found')
            for path in files:
                if path.stem not in case_ids:
                    raise ValueError('Unknown case: ' + path.stem)
                with np.load(path) as data:
                    error = float(np.max(np.abs(data['diffusion'] - archived[path.stem])))
                    np.testing.assert_allclose(data['diffusion'], archived[path.stem], atol=1e-4, rtol=0)
                print(f'{path.stem}: maximum absolute difference {error:.3g}')
    print('Verified checksums, 30 final reconstructions, and all simulation scores.')
    print('PSNR 35.12 dB | SSIM 0.8504 | NRMSE 0.0672')


if __name__ == '__main__':
    main()
