"""Sampling and validation views for the published magnitude-prior recipes."""

import json
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from fetch_artifacts import ROOT, verify_artifacts


def augment(x, rotate180):
    """Apply the original online geometry and intensity perturbations."""
    b, device = len(x), x.device
    if rotate180:
        rotate = torch.rand(b, 1, 1, 1, device=device) < 0.5
        x = torch.where(rotate, torch.rot90(x, 2, (-2, -1)), x)
    angle = (torch.rand(b, device=device) * 2 - 1) * 0.12
    scale = torch.empty(b, device=device).uniform_(0.88, 1.12)
    flip = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0] = angle.cos() * scale * flip
    theta[:, 0, 1] = -angle.sin() * scale
    theta[:, 1, 0] = angle.sin() * scale * flip
    theta[:, 1, 1] = angle.cos() * scale
    theta[:, :, 2] = torch.empty(b, 2, device=device).uniform_(-0.14, 0.14)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    gamma = torch.empty(b, 1, 1, 1, device=device).uniform_(0.85, 1.15)
    gain = torch.empty(b, 1, 1, 1, device=device).uniform_(0.90, 1.08)
    field = F.interpolate(
        torch.randn(b, 1, 4, 4, device=device) * 0.08,
        size=(96, 96),
        mode="bicubic",
        align_corners=False,
    ).exp()
    return (x.clamp_min(0).pow(gamma) * gain * field).clamp(0, 1)


def evenly_spaced(choices, count):
    indices = np.linspace(0, len(choices) - 1, min(count, len(choices)), dtype=int)
    return [choices[i] for i in indices]


def validation_indices(records, rat):
    if rat:
        return evenly_spaced([i for i, r in enumerate(records) if r["view"] == "physical_fov35"], 256)
    subjects = sorted({r["subject"] for r in records if r["species"] == "mouse"})
    selected = []
    for subject in subjects:
        choices = [
            i for i, r in enumerate(records) if r["subject"] == subject and r["view"] == "mouse_fov16"
        ]
        selected.extend(evenly_spaced(choices, 256 // len(subjects)))
    return selected


class Batches:
    def __init__(self, stage, device):
        self.stage = stage
        self.device = device
        dataset = "phantom" if stage == "phantom" else "rodent"
        folder = ROOT / "training_data" / dataset
        verify_artifacts(
            *(f"training_data/{dataset}/{name}" for name in ("manifest.json", "train.npy", "val.npy"))
        )
        meta = json.loads((folder / "manifest.json").read_text())
        self.manifest_hash = meta["original_manifest_sha256"]
        train = np.load(folder / "train.npy", mmap_mode="r")
        val = np.load(folder / "val.npy", mmap_mode="r")
        if stage == "phantom":
            self.images = train
            # The archive interleaves 12 classes. Sample 32 objects per class.
            classes = len(meta["class_order"])
            ids = np.linspace(0, len(val) // classes - 1, 32, dtype=int)
            selected = (ids[:, None] * classes + np.arange(classes)).ravel()
            self.validation = torch.from_numpy(val[selected]).to(device) * 2 - 1
            return

        rat = stage == "rat"
        records = meta["records"]["train"]
        if rat:
            ix = [i for i, r in enumerate(records) if r["species"] == "rat"]
            records = [records[i] for i in ix]
            train = train[ix]
            counts = Counter((r["subject"], r["view"]) for r in records)
            probs = {"physical_fov35": 0.85, "legacy_crop": 0.15}
            weights = [probs[r["view"]] / counts[r["subject"], r["view"]] for r in records]
            self.manifest_hash = meta["pretraining_manifest_sha256"]
        else:
            weights = [r["sample_weight"] for r in records]
        self.weights = torch.tensor(weights, dtype=torch.float32, device=device)
        self.images = torch.from_numpy(train.astype(np.float32) / 65535.0)[:, None].to(device)
        selected = validation_indices(meta["records"]["val"], rat)
        clean = torch.from_numpy(val[selected].astype(np.float32) / 65535.0)[:, None].to(device)
        if not rat:
            clean[::2] = torch.rot90(clean[::2], 2, (-2, -1))
        self.validation = clean * 2 - 1

    def sample(self, count):
        if self.stage == "phantom":
            ids = np.random.randint(len(self.images), size=count)
            clean = torch.from_numpy(self.images[ids]).to(self.device)
        else:
            ids = torch.multinomial(self.weights, count, replacement=True)
            clean = self.images[ids]
        return augment(clean, rotate180=self.stage != "rat") * 2 - 1
