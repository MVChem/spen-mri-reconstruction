# SPEN simulation

This folder contains the forward model behind the 30 benchmark cases. Use it
to simulate SPEN measurements from your own magnitude images or to check how
the benchmark was made. Run commands from the [repository root](../README.md).

## Quick start with your own images

Save magnitudes as an NPY array of shape (N, H, W). H and W must be divisible
by 8. The released priors were trained at 96 × 96. Integer arrays are scaled
by their type maximum. Floating-point arrays must lie in [0, 1]. Otherwise add
`--normalize` to divide each image by its 99.5th percentile.

```sh
python -m pip install -r requirements.txt
python fetch_artifacts.py --group simulation

python -m simulation.generate --images my_images.npy --out runs/my_simulation
python reconstruct.py --manifest runs/my_simulation/manifest.json --case all --out outputs/my_simulation
python -m simulation.score --simulation runs/my_simulation --outputs outputs/my_simulation
```

Simulation runs on CPU. Reconstruction takes about 30 s per case on CPU with
`--device cpu`. For a first test, use images from the training release.

```sh
python fetch_artifacts.py --group rodent-training
python -c "import numpy as np; np.save('my_images.npy', np.load('training_data/rodent/val.npy', mmap_mode='r')[:4])"
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--noise` | 0.01 | Gaussian noise standard deviation in each of the real and imaginary parts |
| `--even-phase` | 0 | Phase error in rad on acquired rows 1, 3, 5, ... It causes odd/even ghosting |
| `--fov-mm` | 16 | Field of view along the SPEN axis |
| `--r-value` | 120 | Time-bandwidth product R of the 180° chirp |
| `--seed` | 0 | Receiver fields and noise |

Scores depend on the source images. In the paper benchmark, mean SSIM is 0.95 for
ds005236, 0.84 for ds006663 and 0.59 for ds002868.

The output folder contains three files.

| File | Contents |
| --- | --- |
| `simulation.npz` | Everything the reconstruction reads, in the format of the [released benchmark](https://huggingface.co/datasets/txz32102/spen-mri-simulation) |
| `manifest.json` | Cases, sampler settings and simulation parameters |
| `reference.npz` | Reference magnitudes and complex receiver fields, used for scoring |

## Forward model

For a magnitude image m in [0, 1] and receiver c, the measurement is

```text
y_c = P A (S_c m) + n_c
```

1. **Receiver field S_c.** Four Gaussian amplitudes sit on a ring around the
   image. Each has a smooth phase plus a random gain, constant phase and linear
   phase. The phase also stands for the object phase. The fields are scaled to
   unit root sum of squares. [forward.py](forward.py)
2. **SPEN encoding A.** The chirp writes the quadratic phase a·y² with
   a = −2πR / FOV². Acquired line m adds a linear phase, which moves the
   stationary point by one pixel per line. Each matrix entry integrates the
   phase over one pixel to second order. A is scaled to unit spectral norm.
   [encoding.py](encoding.py)
3. **Row phase P.** Optional constant phase on every second acquired row.
   The benchmark uses none.
4. **Noise n_c.** Independent complex Gaussian noise.

The readout axis is already in image space, so each image column is encoded
independently. The model describes ideal line encoding. It omits relaxation,
field inhomogeneity, motion and the measured chirp profile.

`encoding.py` also returns the approximate inverse `inva`, which is the
Gaussian-weighted adjoint of A, and the half-resolution decoders `odd` and
`even`. The reconstruction uses them to estimate phase from the measurements.
It reads the real receiver amplitudes and does not read the simulated phase.

## Check the paper benchmark

The 30 references are slices from 15 test mice, two per mouse, at 16 mm field
of view and 96 × 96 pixels. Each comes from `rodent/test.npy` in the
[training release](https://huggingface.co/datasets/txz32102/spen-mri-training).
The [case manifest](https://huggingface.co/datasets/txz32102/spen-mri-simulation/blob/main/inputs/manifest.json)
lists the source slice and orientation.

```sh
python fetch_artifacts.py --group simulation
python fetch_artifacts.py --group rodent-training
python -m simulation.generate --benchmark
```

| Quantity | Value |
| --- | --- |
| Grid and field of view | 96 × 96, 16 mm |
| R of the 180° chirp | 120 |
| Rows acquired | All 96 |
| Noise per component | 0.01 |
| Sampler seed | 72 |

The command runs on CPU. It rebuilds the references, encoding matrices and
noise-free measurements, then checks that the archived observations differ from
them by noise of the stated level. The complex receiver fields are stored in
`inputs/forward_model.npz`.

The archived noise came from the CUDA random generator, which gave different
draws on another GPU model. Use the archived observations to compare with the
paper. New simulations use CPU generators, so a seed gives the same case on
every machine.
