# Paper figure and fMRI analysis scripts

Scripts behind Figs. 4, 6 and 7 and supplementary Fig. S1 of the SPEN reconstruction paper. This folder holds code without data. Acquired phantom and olfactory-bulb fMRI data, masks, event timings, intermediate arrays and figure outputs are not included, so the fMRI scripts do not run from this repository alone.

| Folder | Contents |
|---|---|
| `fig4_acquired_phantom/` | Fig. 4 layout from saved reconstruction arrays |
| `fig6_olfactory_fmri/` | Fig. 6 plot inputs and layout |
| `fig7_ob_fmri/scout/` | Series loading, event onsets, early reconstruction pilots and diagnostics |
| `fig7_ob_fmri/build/` | Fixed-protocol reconstruction jobs, functional analysis (tSNR, GLM, responses, injection controls) |
| `fig7_ob_fmri/classical/` | Polynomial PhaseMap + InvA and PhaseMap + Tikhonov baselines |
| `fig7_ob_fmri/prior_ft/` | Retrained-prior controls (simulation-matched and leave-one-animal-out fMRI fine-tuning) |
| `fig7_ob_fmri/prior_fit/` | Denoiser noise-level diagnostic |
| `fig7_ob_fmri/v3/` | Fig. 7 and Fig. S1 (noise vs edge sharpness) |

## Configuration

Paths come from environment variables:

- `SPEN_CODE`: root of this repository (default `.`)
- `SPEN_DATA`: data and output root (default `spen_data`), holding `ob_fmri/`, `figure_data/`, `hf_cache/` and `logs/`
- `SPEN_PYTHON`: Python interpreter for the shell and Slurm scripts (default `python3`)

The Slurm scripts write logs to `logs/` under the submission directory. Site-specific account, partition, QOS and node options were removed, so add your own before submitting. Session identifiers that carried personal names were replaced with neutral ones (`SessionR`, `ob_raw`, `dl_input`).

The diffusion prior checkpoints are the ones listed in the main README.
