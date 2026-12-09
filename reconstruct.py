"""Reconstruct SPEN simulation cases from local observations."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from fetch_artifacts import verify_artifacts

from src.initialization import AcquiredPhaseInitConfig
from src.pipeline import calibrate_hybrid_phase, reconstruct_hybrid_phase
from src.prior import load_strong_prior
from src.refinement import IterativePhaseConfig

ROOT = Path(__file__).resolve().parent


def reconstruct(case, config, prior, device, output):
    with np.load(ROOT / case['input']) as data:
        arrays = {key: data[key].copy() for key in data.files}
    if case['cohort'] == 'simulation':
        index = case['index']
        for key in ['observation', 'initial']:
            arrays[key] = arrays[key][index:index + 1]
    tensors = {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}
    # Preserve scanner tensor layout and its floating-point reduction order.
    for key, strides in case.get('tensor_strides', {}).items():
        value = tensors[key]
        restored = torch.empty_strided(value.shape, strides, dtype=value.dtype, device=device)
        tensors[key] = restored.copy_(value)
    calibration = calibrate_hybrid_phase(tensors['observation'], tensors['encoding'],
        tensors['inva'], tensors['odd'], tensors['even'], tensors['amplitudes'],
        common_phase_enabled=case['common_scanner_phase'],
        initialization=AcquiredPhaseInitConfig(**config['initialization']),
        refinement=IterativePhaseConfig(**config['refinement']))
    image, phase, residual, _, report = reconstruct_hybrid_phase(prior,
        tensors['encoding'], calibration, tensors['initial'],
        refinement=IterativePhaseConfig(**config['refinement']), **case['sampler'])
    assert not any(p.requires_grad or p.grad is not None for p in prior.parameters())
    native = ((image[0, 0] + 1) / 2).cpu().numpy()
    display = np.clip(native.clip(0, 1) / case['display_scale'], 0, 1)
    if case['rotate_display_180']:
        display = np.rot90(display, 2).copy()
    assert np.isfinite(native).all()
    np.savez_compressed(output / (case['id'] + '.npz'), diffusion=native,
        display=display, final_phase=phase.cpu().numpy(), field_residual=residual.cpu().numpy())
    record = dict(case=case['id'], sampler=case['sampler'],
        calibration=calibration['report'], refinement=report)
    (output / (case['id'] + '.json')).write_text(json.dumps(record, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='simulation_03', help='Case ID or all')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs')
    args = parser.parse_args()
    manifest = 'inputs/manifest.json'
    verify_artifacts(manifest)
    config = json.loads((ROOT / manifest).read_text())
    selected = [c for c in config['cases'] if args.case in ['all', c['id']]]
    if not selected:
        parser.error('Unknown case: ' + args.case)
    required = dict.fromkeys(
        case[key] for case in selected for key in ('checkpoint', 'input')
    )
    verify_artifacts(*required)
    args.out.mkdir(parents=True, exist_ok=True)
    for case in selected:
        for suffix in ['.npz', '.json']:
            path = args.out / (case['id'] + suffix)
            if path.exists():
                raise FileExistsError('Choose a fresh output folder: ' + str(path))
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    loaded, prior = None, None
    for case in selected:
        if loaded != case['checkpoint']:
            prior, _ = load_strong_prior(ROOT / case['checkpoint'], device)
            loaded = case['checkpoint']
        started = time.monotonic()
        print('Reconstructing ' + case['id'], flush=True)
        reconstruct(case, config, prior, device, args.out)
        print(f'Saved {case["id"]} ({time.monotonic() - started:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
