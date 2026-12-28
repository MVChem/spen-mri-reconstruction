# Training the magnitude priors

The prior is a denoiser trained on clean magnitude images. It never sees SPEN
measurements or phase. The same frozen network is then used by the
[reconstruction](../README.md#reproduce-the-benchmark). Training has two stages.

```text
random weights ── rat, 5,000 steps ──┬── simulation, 30,000 steps   (mouse + rat)
                                     ├── rodent, 30,000 steps       (mouse + rat)
                                     └── phantom, 30,000 steps      (synthetic objects)
```

We release the rat weights, so most users start at the second stage.

## 1. Set up

Use Python 3.11+ and a CUDA-enabled PyTorch install on a GPU with bfloat16
support. Run all commands from the [repository root](../README.md).

```sh
git clone --branch v0.3.0 https://github.com/MVChem/spen-mri-reconstruction.git
cd spen-mri-reconstruction
python -m pip install -r requirements.txt
```

## 2. Download and check the data

```sh
python fetch_artifacts.py --group training
python fetch_artifacts.py --group pretraining
python -m training.verify_data
```

| Group | Size | Needed for |
| --- | ---: | --- |
| `rodent-training` | 441 MB | `rat`, `simulation` and `rodent` stages |
| `phantom-training` | 3.00 GB | `phantom` stage |
| `training` | 3.44 GB | Both, and `training.verify_data` |
| `pretraining` | 115 MB | Starting weights for the second stage |

The files go to `training_data/` and `pretraining/`. No account or token is
needed. The check covers the SHA-256 digests, view and class counts, and
separation of animals, source volumes and split groups. If you have also
downloaded the simulation benchmark, it checks that all benchmark views belong
to the test partition. The [dataset card](https://huggingface.co/datasets/txz32102/spen-mri-training)
describes the arrays.

## 3. Test that training starts

```sh
python -m training.train --stage simulation --stop-after 200 --out runs/smoke
python -m training.train --stage simulation --stop-after 210 --out runs/smoke --resume
```

The first command loads the released rat weights, trains 200 steps, validates
and saves. The second continues from the saved state. On an RTX PRO 6000
this gave a validation loss of 0.1372 at step 200 and 0.1370 at step 210,
compared to 0.1586 for the starting weights.

## 4. Train a prior

| Stage | Training images | Starting weights | GPUs in the paper |
| --- | --- | --- | --- |
| `simulation` | 18,037 mouse and rat views | `rat_single.safetensors` | 1 |
| `rodent` | 18,037 mouse and rat views | `rat_ddp.safetensors` | 4 |
| `phantom` | 73,728 synthetic magnitudes | `rat_single.safetensors` | 4 |

The trainer selects the starting weights. Each command runs 30,000 steps.
Choose a fresh output folder for each.

```sh
python -m training.train --stage simulation --out runs/simulation
torchrun --standalone --nproc-per-node=4 -m training.train --stage rodent --out runs/rodent
torchrun --standalone --nproc-per-node=4 -m training.train --stage phantom --out runs/phantom
```

Every stage also runs on one GPU with `python -m training.train`. The effective
batch stays at 96. The trainer accumulates gradients over more microbatches
when fewer GPUs are available.

On one RTX PRO 6000 (96 GB) the `simulation` stage took 0.13 s per step, or about
1.1 hours for 30,000 steps before validation and saving. Peak memory was 4.5 GB.
This estimate comes from a 200-step run.

| Option | Default | Meaning |
| --- | --- | --- |
| `--batch` | 24 | Microbatch per GPU. Use 12 or 8 for less memory |
| `--accumulate` | Automatic | Microbatches per step, chosen for an effective batch of 96 |
| `--stop-after` | Full run | Stop early and keep the full learning-rate schedule |
| `--save-every` | 1000 | Steps between validation and saving |
| `--init` | Released rat weights | Your own starting weights |
| `--resume` | Off | Continue the run in `--out` |
| `--seed` | 19 | Weights, sampling and noise |

## 5. Follow the run

The log prints the training loss every 100 steps and the validation loss every
1,000 steps. Each output folder contains

| File | Contents |
| --- | --- |
| `best.safetensors` | EMA weights with the lowest validation loss |
| `last.safetensors` | EMA weights at the last save |
| `latest.pt` | Model, optimizer, EMA and random states for `--resume` |
| `recipe.json` | Settings and data hashes |

Validation uses fixed images and fixed noise, so its values are comparable
between runs of the same stage. The released weights give these values.

| Weights | `rat` stage | `simulation` and `rodent` stages | `phantom` stage |
| --- | ---: | ---: | ---: |
| `rat_single` | 0.0855 | 0.1586 | 0.0998 |
| `rat_ddp` | 0.0854 | | |
| `simulation` | | 0.1140 | |
| `rodent` | | 0.1136 | |
| `phantom` | | | 0.0433 |

The `rat_single` row also shows where the second stage starts.

To resume, repeat the original command with `--resume`. The stage, GPU count,
batch, accumulation, seed and starting weights must match.

## 6. Reconstruct with your prior

```sh
python fetch_artifacts.py --group simulation
python reconstruct.py --case simulation_03 --prior runs/simulation/best.safetensors --out outputs/retrained
```

Use `--case all` for the 30 simulations. To test on new measurements, simulate
them from your own images with the [simulation guide](../simulation/README.md).
`verify.py --outputs` compares images with those from the released weights,
so it does not apply to a retrained prior.

## Train from random weights

The rat stage uses 8,413 views from 106 rats. It stops at step 5,000 of a
30,000-step cosine schedule. Start the next stage from **last.safetensors**,
which holds the step-5,000 EMA. The optimizer starts fresh.

```sh
python -m training.train --stage rat --out runs/rat_single
python -m training.train --stage simulation --init runs/rat_single/last.safetensors --out runs/new_simulation
torchrun --standalone --nproc-per-node=4 -m training.train --stage phantom --init runs/rat_single/last.safetensors --out runs/new_phantom

torchrun --standalone --nproc-per-node=4 -m training.train --stage rat --out runs/rat_ddp
torchrun --standalone --nproc-per-node=4 -m training.train --stage rodent --init runs/rat_ddp/last.safetensors --out runs/new_rodent
```

## Recipe

- **Network.** [EDM U-Net](../src/prior.py) with 14.4 million parameters, base
  width 64, channel multipliers (1, 2, 2, 4), two residual blocks per level,
  dropout 0.1 and attention at the 12 × 12 bottleneck.
- **Objective.** EDM denoising loss with log σ distributed as N(−1.2, 1.2²)
  and σ_data = 0.5. Images are in [−1, 1].
- **Optimizer.** AdamW with zero weight decay and peak learning rate 0.0002.
  A 500-step warmup precedes cosine decay to 15%. Gradient norms are clipped
  at 1. EMA decay is `min(0.9995, (1 + step) / (10 + step))`.
- **Sampling.** [data.py](data.py) balances animals within each species. The
  `simulation` and `rodent` stages draw 80% mouse and 20% rat. Mouse views use
  16 and 24 mm fields of view. Rat views use 35 mm plus legacy crops. The
  `phantom` stage draws uniformly from the 12 balanced classes.
- **Augmentation.** Random rotation, scaling, shift, flip, gamma, gain and a
  smooth bias field are applied online.
- **Validation.** Fixed noise with seed 20260908.

This is a portable implementation of the training used in the paper. New runs
can yield different weights as the GPU count, random draws and library versions
change. The [published weights](https://huggingface.co/txz32102/spen-mri-diffusion-priors)
are the original training tensors.
