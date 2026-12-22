# Training the magnitude priors

Run commands from the [repository root](../README.md) with Python 3.11+
and CUDA-enabled PyTorch. The training path uses bfloat16 convolution and
attention. The released models have 14.4 million parameters each.

## Download and check the data

```sh
python -m pip install -r requirements.txt
python fetch_artifacts.py --group training
python fetch_artifacts.py --group pretraining
python -m training.verify_data
```

The [training dataset](https://huggingface.co/datasets/txz32102/spen-mri-training)
has separate `rodent` and `phantom` folders. The verification command checks
the SHA-256 digests, view and class counts, and separation of animals, source
volumes and split groups. If you have also downloaded the simulation benchmark,
it checks that all benchmark views belong to the test partition.

For smaller downloads use `--group rodent-training` (441 MB) or
`--group phantom-training` (3.00 GB). The trainer reads the corresponding
`train.npy`, `val.npy` and `manifest.json` files. The dataset verification
command expects both collections. The test arrays are reserved for evaluation.

## Train from the released rat initializations

| Stage | Training images | Released initialization | Reference execution |
| --- | --- | --- | --- |
| `simulation` | 18,037 mixed rodent views | `rat_single.safetensors` | One GPU with 4 accumulated microbatches |
| `rodent` | 18,037 mixed rodent views | `rat_ddp.safetensors` | Four GPUs |
| `phantom` | 73,728 generated magnitudes | `rat_single.safetensors` | Four GPUs |

The trainer selects each starting EMA automatically. Each command starts a
separate 30,000-step run. Choose a fresh output folder for each.

```sh
python -m training.train --stage simulation --out runs/simulation
torchrun --standalone --nproc-per-node=4 -m training.train --stage rodent --out runs/rodent
torchrun --standalone --nproc-per-node=4 -m training.train --stage phantom --out runs/phantom
```

For one GPU, use `python -m training.train` for any stage. Add `--stop-after 2`
to check a run before investing in the full schedule. The default microbatch
is 24 per GPU. With fewer GPUs the trainer automatically accumulates gradients
to keep the effective batch at 96. Reduce `--batch` to 12 or 8 for lower memory use.

## Train from random initialization

The rat stage uses 8,413 views from 106 rats, selected in archive order.
It stops at step 5,000 of a 30,000-step cosine schedule. Initialize the next
stage from **last.safetensors** to use the step-5,000 EMA. Each second stage
starts with a fresh optimizer.

```sh
python -m training.train --stage rat --out runs/rat_single
python -m training.train --stage simulation --init runs/rat_single/last.safetensors --out runs/new_simulation
torchrun --standalone --nproc-per-node=4 -m training.train --stage phantom --init runs/rat_single/last.safetensors --out runs/new_phantom

torchrun --standalone --nproc-per-node=4 -m training.train --stage rat --out runs/rat_ddp
torchrun --standalone --nproc-per-node=4 -m training.train --stage rodent --init runs/rat_ddp/last.safetensors --out runs/new_rodent
```

## Resume and use a model

Every 1,000 steps and at the requested stopping point, training writes the
last and best-validation EMA weights, `recipe.json` and a local `latest.pt`
with optimizer and RNG states. Resume with the same stage, GPU count,
batch, accumulation, seed and initialization. For example, after the
two-step run in the [quickstart](../README.md#train-the-priors), run

```sh
python -m training.train --stage simulation --out runs/smoke --resume
```

To reconstruct a case with a newly trained prior, run

```sh
python fetch_artifacts.py --group simulation
python reconstruct.py --case simulation_03 --prior runs/simulation/best.safetensors --out outputs/retrained
```

The numerical comparison in `verify.py --outputs` is for the released weights.
New training runs can yield different images as the GPU count, random draws,
library versions and kernels change.

## Recipe

- [Data sampling](data.py) balances animals within species. The mixed stage
  samples 80% mouse and 20% rat. It uses both 16 and 24 mm fields of view
  for mice and physical 35 mm views plus legacy crops for rats.
- The clean images receive online geometry, gamma, gain and smooth bias
  perturbations. The network sees magnitudes in [−1, 1]. The synthetic
  sampler draws uniformly across the balanced training array.
- [Trainer](train.py) uses an EDM denoising objective with log σ distributed
  as N(−1.2, 1.2²), AdamW with zero weight decay, peak learning rate 0.0002,
  a 500-step warmup, cosine decay to 15% and gradient norm clipping at 1.
  EMA decay is `min(0.9995, (1 + step) / (10 + step))`.
- Validation uses fixed noise and seed 20260908. Model training defaults to
  seed 19 with per-rank streams. The [published weights](https://huggingface.co/txz32102/spen-mri-diffusion-priors)
  retain the original training tensors. This package provides a portable
  implementation of the training recipes.
