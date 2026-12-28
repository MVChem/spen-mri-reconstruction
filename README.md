# Diffusion-Regularized Inversion with Phase Calibration for SPEN MRI

Reconstruct spatiotemporally encoded (SPEN) MRI from complex measurements,
estimate phase from the observations and train the magnitude diffusion priors.
This release covers **30 simulations and 11 lab acquisitions**.

[Quickstart](#reproduce-the-benchmark) · [Acquired data](#reconstruct-acquired-data) ·
[Simulation](#simulate-spen-data) ·
[Training](#train-the-priors) · [Data preparation](data_preparation/README.md) ·
[Paper figures](paper_figures/README.md) · [MIT license](LICENSE)

![Reference magnitude, reconstruction and absolute error for simulation_03](https://huggingface.co/datasets/txz32102/spen-mri-simulation/resolve/v0.2.0/preview.png)

## Downloads

All four Hugging Face repositories support anonymous downloads. The commands
below select the files needed for each task. [artifacts.json](artifacts.json)
pins each revision and SHA-256 digest.

| Resource | Contents | Download from this checkout |
| --- | --- | --- |
| [Simulation benchmark](https://huggingface.co/datasets/txz32102/spen-mri-simulation) | 30 cases, references, outputs, scores and simulation prior | `python fetch_artifacts.py --group simulation` |
| [Acquired SPEN](https://huggingface.co/datasets/txz32102/spen-mri-acquired) | 7 rodent frames, 4 fruit and phantom cases, comparisons and both priors | `python fetch_artifacts.py --group acquired` |
| [Training data](https://huggingface.co/datasets/txz32102/spen-mri-training) | Clean magnitude arrays, partitions, source records and generator seeds | `python fetch_artifacts.py --group training` |
| [Inference weights](https://huggingface.co/txz32102/spen-mri-diffusion-priors/tree/v0.2.0/checkpoints) | Three final exponential moving average (EMA) checkpoints | `python fetch_artifacts.py --group weights` |
| [Pretraining weights](https://huggingface.co/txz32102/spen-mri-diffusion-priors/tree/v0.2.0/pretraining) | Two rat EMA initializations at step 5,000 | `python fetch_artifacts.py --group pretraining` |

For every file in the manifest, run `python fetch_artifacts.py --group all`
(3.75 GB). Allow additional space for the Hugging Face cache. For just the 41
reconstruction cases and their models use `--group reconstruction` (191 MB).
Repeated calls check existing files and skip matching content.

### Individual SafeTensors files

| Final prior | Starting weights | Use |
| --- | --- | --- |
| [simulation](https://huggingface.co/txz32102/spen-mri-diffusion-priors/resolve/v0.2.0/checkpoints/simulation.safetensors) | [rat_single](https://huggingface.co/txz32102/spen-mri-diffusion-priors/resolve/v0.2.0/pretraining/rat_single.safetensors) | `simulation_00` through `simulation_29` |
| [rodent](https://huggingface.co/txz32102/spen-mri-diffusion-priors/resolve/v0.2.0/checkpoints/rodent.safetensors) | [rat_ddp](https://huggingface.co/txz32102/spen-mri-diffusion-priors/resolve/v0.2.0/pretraining/rat_ddp.safetensors) | `rodent_00` through `rodent_06` |
| [phantom](https://huggingface.co/txz32102/spen-mri-diffusion-priors/resolve/v0.2.0/checkpoints/phantom.safetensors) | [rat_single](https://huggingface.co/txz32102/spen-mri-diffusion-priors/resolve/v0.2.0/pretraining/rat_single.safetensors) | `phantom_00` through `phantom_03` |

See the [model card](https://huggingface.co/txz32102/spen-mri-diffusion-priors)
for architecture, source data and checkpoint provenance.

## Reproduce the benchmark

Use Python 3.11 or later. The reference run used Python 3.12.9, PyTorch
2.11.0 and an NVIDIA RTX 4090. Download and verification work on CPU.
For reconstruction and training use CUDA-enabled PyTorch with BF16 support.

```sh
git clone --branch v0.3.0 https://github.com/MVChem/spen-mri-reconstruction.git
cd spen-mri-reconstruction
python -m pip install -r requirements.txt
python fetch_artifacts.py
python verify.py
python reconstruct.py --case simulation_03 --device cuda:0 --out outputs/example
python verify.py --outputs outputs/example
```

The default download is 69 MB. The first verification recomputes the scores
from the archived reconstructions. The second compares your new magnitude
image to its archived counterpart. Use `--case all` for the 30 simulations.
Choose a fresh output directory for each run. GPU models and library versions
change the result slightly. The check accepts a relative difference up to 2%.

| Metric | Mean ± sample standard deviation |
| --- | ---: |
| PSNR | 35.12 ± 0.83 dB |
| SSIM | 0.8504 ± 0.1159 |
| NRMSE | 0.0672 ± 0.0124 |

We average the two cases for each mouse before summarizing across 15 test
mice. [Per-case metrics](https://huggingface.co/datasets/txz32102/spen-mri-simulation/blob/v0.2.0/results/metrics.csv)
and [source anatomy](https://huggingface.co/datasets/txz32102/spen-mri-simulation#source-anatomy)
are available on the Hub.

## Reconstruct acquired data

The [case list](https://huggingface.co/datasets/txz32102/spen-mri-acquired/blob/v0.2.0/cases.csv)
covers four animals and four objects. Each NPZ supplies normalized complex
measurements, the encoding and decoding matrices, receiver amplitudes and
initial noise. These are the inputs used for reconstruction. Raw scanner
directories and fMRI time series are outside this release.

```sh
python fetch_artifacts.py --group acquired
python reconstruct.py --case acquired --device cuda:0 --out outputs/acquired
python verify.py --group acquired --outputs outputs/acquired
```

Use `--case rodent_00` or `--case phantom_00` for a single case. RARE images
are unregistered visual references. The acquired verifier checks numerical
agreement with the archived results. It does not compute reference-based
image quality scores.

### Run all 41 cases

```sh
python fetch_artifacts.py --group reconstruction
python reconstruct.py --case both --device cuda:0 --out outputs/complete
python verify.py --group reconstruction --outputs outputs/complete
```

The [inference pipeline](src/pipeline.py) calibrates phase from the measurements
and runs 60 sampling steps with a frozen prior. The reference images are
used only for evaluation. Each output NPZ contains the native magnitude
(`diffusion`), the paper view (`display`), `final_phase` and `field_residual`.
The adjacent JSON records calibration and refinement. The verifier checks
the supplied NPZ files at a relative L2 tolerance of 2% for simulations and 10%
for acquired frames, whose phase fit varies more between GPU models. On an RTX
PRO 6000, ten acquired frames differed by at most 1.4% and `rodent_06` by 5.1%.
Set `--tolerance` for a stricter check on matching hardware.

## Simulate SPEN data

The [simulation guide](simulation/README.md) explains the forward model and
how the benchmark was made from the rodent test images. To simulate, reconstruct
and score your own magnitude images, run

```sh
python fetch_artifacts.py --group simulation
python -m simulation.generate --images my_images.npy --out runs/my_simulation
python reconstruct.py --manifest runs/my_simulation/manifest.json --case all --out outputs/my_simulation
python -m simulation.score --simulation runs/my_simulation --outputs outputs/my_simulation
```

## Train the priors

The [rodent collection](https://huggingface.co/datasets/txz32102/spen-mri-training/tree/v0.2.0/rodent)
has 18,037 training views from 219 animals. Rat pretraining uses 8,413 of
these views. The [synthetic collection](https://huggingface.co/datasets/txz32102/spen-mri-training/tree/v0.2.0/phantom)
has 73,728 training images across 12 classes. All 15 simulation mice are
in the held-out test partition.

```sh
python fetch_artifacts.py --group training
python fetch_artifacts.py --group pretraining
python -m training.verify_data
python -m training.train --stage simulation --stop-after 200 --out runs/smoke
```

The [training guide](training/README.md) goes step by step through setup, a
short test, full runs, expected losses, resuming and using your own prior. To regenerate
the data, see [rodent preprocessing and phantom replay](data_preparation/README.md).

## Paper figures

[Figure 4 instructions](paper_figures/README.md#reproduce-figure-4) use
the released phantom comparison arrays. The acquired download also includes
[rodent comparison arrays](https://huggingface.co/datasets/txz32102/spen-mri-acquired/resolve/v0.2.0/results/rodent_comparisons.npz).
[Olfactory fMRI scripts](paper_figures/README.md) cover Figs. 6, 7 and S1.
Their source series, masks and event timings remain unpublished here.

## Citation and reuse

The [MIT License](LICENSE) covers our code, model weights and contributions
to the released datasets. Commercial use, modification and redistribution
are permitted under its terms. Retain the copyright and permission notices
when distributing copies or substantial portions. The original OpenNeuro
anatomy remains CC0. See [SPENPy's MIT notice](THIRD_PARTY.txt) for the
third-party routines in `src/scanner_phase.py`.

Please cite the accompanying work by Hongkang Chu, Xinjie Liu, Gang Chen,
Chaoyang Liu, Lucio Frydman and Qingjia Bao using [CITATION.cff](CITATION.cff).
The [source records](https://huggingface.co/datasets/txz32102/spen-mri-training/blob/v0.2.0/rodent/sources.json)
list the original studies, authors and requested acknowledgments.
