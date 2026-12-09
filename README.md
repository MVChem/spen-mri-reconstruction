# Diffusion-Regularized Inversion with Phase Calibration for SPEN MRI

Reproduce 30 fully sampled spatiotemporally encoded (SPEN) MRI simulations from
15 mice using a frozen magnitude diffusion prior, measurement-based phase
calibration, and 60-step reconstruction. The benchmark achieved **35.12 ± 0.83
dB PSNR**, **0.8504 ± 0.1159 SSIM**, and **0.0672 ± 0.0124 NRMSE**. Values are
means and sample standard deviations across 15 mice, after averaging two
samples per mouse.

- Three cohort-specific EMA checkpoints in SafeTensors. [Hugging Face model](https://huggingface.co/txz32102/spen-mri-diffusion-priors)
- Simulation observations, reference magnitudes, archived reconstructions, and per-case scores. [Hugging Face dataset](https://huggingface.co/datasets/txz32102/spen-mri-simulation)

![A TurboRARE reference, its SPEN reconstruction, and absolute error for simulation_03](https://huggingface.co/datasets/txz32102/spen-mri-simulation/resolve/v0.1.0/preview.png)

## Reproduce the benchmark

Use Python 3.11 or newer and a CUDA-enabled PyTorch install. The reference
environment used Python 3.12.9, PyTorch 2.11.0, and an NVIDIA RTX 4090.

```sh
git clone --branch v0.1.0 https://github.com/MVChem/spen-mri-reconstruction.git
cd spen-mri-reconstruction
python -m pip install -r requirements.txt
python fetch_artifacts.py
python verify.py
python reconstruct.py --case simulation_03 --device cuda:0 --out outputs
python verify.py --outputs outputs
```

`fetch_artifacts.py` downloads approximately 69 MB from pinned Hub revisions and
checks SHA-256 hashes. `verify.py` recomputes the archived scores. The final
command also checks fresh numerical output against its archived counterpart.
Use `--case all` to run `simulation_00` through `simulation_29` in a fresh
output directory.

The reconstruction reads complex observations, encoding matrices, real
receiver amplitudes, and the archived initial noise. The verifier reads the
reference magnitudes separately. Each output NPZ stores the native magnitude
(`diffusion`), the display magnitude (`display`), and the fitted phase arrays.
The accompanying JSON records the calibration and refinement trace.

## Citation and reuse

Cite the accompanying work by Hongkang Chu, Xinjie Liu, Gang Chen, Chaoyang Liu,
Lucio Frydman, and Qingjia Bao. [Software citation](CITATION.cff)

Cite the underlying OpenNeuro studies when using the simulations.
[Source dataset citations](https://huggingface.co/datasets/txz32102/spen-mri-simulation#source-anatomy)

Contact the authors for project code, checkpoint, and benchmark reuse terms.
[Third-party SPENPy notice](THIRD_PARTY.txt)
