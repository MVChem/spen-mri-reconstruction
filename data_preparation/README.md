# Rebuild the training arrays

[Ready-to-use arrays](https://huggingface.co/datasets/txz32102/spen-mri-training)
are available with `python fetch_artifacts.py --group training`. The following
steps are optional. They rebuild the data in separate output folders.

Run commands from the repository root. For the original generator's numerical
environment use Python 3.12 and the [pinned dependencies](../requirements-preparation.txt).

```sh
python -m pip install -r requirements.txt -r requirements-preparation.txt
python fetch_artifacts.py --group training
```

## Rodent anatomy

```sh
python data_preparation/prepare_rodent.py --raw runs/openneuro --download --out runs/rebuilt_rodent
```

The script fetches only missing source volumes from the public OpenNeuro
S3 bucket and verifies their recorded hashes. To use an existing collection,
omit `--download` and specify the directory containing the four dataset
folders. For one split add `--split test`, `--split val` or `--split train`.

The [manifest](https://huggingface.co/datasets/txz32102/spen-mri-training/blob/v0.2.0/rodent/manifest.json)
defines the exact 345 source volumes, retained slices, field of view, order,
subject assignments and split groups. The preprocessor uses these selections,
orients the physical coronal planes and resamples onto a 96 × 96 grid.
Each image is normalized by its 99.5th percentile and stored as uint16.
For the 1,367 legacy views, the input is the archived 8-bit crop from
`rodent/legacy_crops.npz`. The script checks each rebuilt NPY file against
the original SHA-256 value before saving it.

| OpenNeuro source | Use |
| --- | --- |
| [ds002870](https://doi.org/10.18112/openneuro.ds002870.v1.0.1) | Rat RARE anatomy |
| [ds002868](https://doi.org/10.18112/openneuro.ds002868.v1.0.1) | Mouse RARE anatomy |
| [ds005236](https://doi.org/10.18112/openneuro.ds005236.v1.0.0) | Adult C58 mouse anatomy |
| [ds006663](https://doi.org/10.18112/openneuro.ds006663.v1.0.3) | Longitudinal mouse anatomy |

All four sources retain their CC0 status. See the [source metadata](https://huggingface.co/datasets/txz32102/spen-mri-training/blob/v0.2.0/rodent/sources.json)
for authors and acknowledgments.

## Synthetic fruit and geometric objects

Replay one archived test image and its underlying parameters with

```sh
python data_preparation/generate_phantom.py --replay-records training_data/phantom/test_records.jsonl --replay-index 17 --out runs/replay
```

To regenerate all 78,336 objects with the recorded master seed 2026092302, run

```sh
python data_preparation/generate_phantom.py --workers 8 --out runs/rebuilt_phantom
```

The default split sizes are 73,728, 2,304 and 2,304. The generator writes
float32 NPY arrays, JSONL records, a manifest, a source snapshot and previews.
The seeds specify independent objects for each split. The checksum for the
frozen [generator](generate_phantom.py) is stored in the published manifest.
Replay checks this checksum before generating an example. Keep its original
line endings. The synthetic images represent magnitude structure. Earlier
acquisitions informed the design qualitatively. No acquired pixels are used
as training targets.
