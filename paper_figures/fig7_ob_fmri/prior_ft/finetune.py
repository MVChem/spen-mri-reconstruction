"""Fine-tune the rodent EDM prior with geometry- and subject-balanced batches."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys

THREADS = min(8, max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(THREADS)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(os.environ.get("SPEN_DATA", "spen_data"))
SCRATCH = ROOT / "ob_fmri/prior_ft"
os.environ.setdefault("MPLCONFIGDIR", str(SCRATCH / "cache/matplotlib"))
ARCH = ROOT / "data/neutral39_bundle/extracted/reconstruction_code"
sys.path.insert(0, str(ARCH))

import numpy as np
import torch
from safetensors.torch import load_file, save_file
import torch.nn.functional as F
from src.prior import StrongPrior, sigma_schedule

GEOMS = {"N": (64, 128), "T": (72, 96)}
SNAP = ROOT / "hf_cache/models--txz32102--spen-mri-diffusion-priors/snapshots/2c3540043675ee6221dda7e3847cb86dfe59efbd"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


class Dataset:
    def __init__(self, root, stage):
        self.manifest_sha = sha(root / "manifest.json")
        m = json.loads((root / "manifest.json").read_text())
        records = m["records"]
        subjects = {r["subject"] for r in records}
        self.fold = m.get("fold")
        self.frame_subjects = sorted(m["fmri_frame_subjects"])
        if stage == 1:
            assert self.frame_subjects == [] and subjects.isdisjoint(set("ABCDE"))
            self.appearance_subjects = sorted(m["appearance_subjects"])
            assert self.appearance_subjects == list("CDE")
            train_ids = {r["subject"] for r in records if r["split"] == "train"}
            val_ids = {r["subject"] for r in records if r["split"] == "val"}
            assert train_ids and val_ids and train_ids.isdisjoint(val_ids)
        else:
            allowed = {"N": set("BCD"), "T": set("ACD")}[self.fold]
            assert subjects == allowed == set(self.frame_subjects)
        self.images, self.weights, self.geom_prob = {}, {}, {}
        for split in ("train", "val"):
            totals = []
            for geom, shape in GEOMS.items():
                filename = f"geom{geom}_{split}.npy"
                info = m["arrays"][filename]
                if sha(root / filename) != info["sha256"]:
                    raise ValueError(f"Array checksum mismatch: {filename}")
                array = np.load(root / filename, mmap_mode="r", allow_pickle=False)
                rows = sorted((r for r in records if (r["geometry"], r["split"]) == (geom, split)),
                              key=lambda r: r["index"])
                if (array.shape != (len(rows), *shape) or
                        [r["index"] for r in rows] != list(range(len(rows)))):
                    raise ValueError(f"Manifest index or array shape mismatch: {filename}")
                weights = np.asarray([r["weight"] for r in rows], dtype=np.float64)
                if not len(weights) or not np.all(np.isfinite(weights) & (weights > 0)):
                    raise ValueError(f"Invalid weights: {filename}")
                self.images[split, geom] = array
                self.weights[split, geom] = weights / weights.sum()
                totals.append(weights.sum())
            self.geom_prob[split] = np.array(totals) / sum(totals)

    def draw(self, split, geom, count, rng):
        indices = rng.choice(len(self.images[split, geom]), size=count,
                             p=self.weights[split, geom], replace=True)
        return self.images[split, geom][indices]


def augment_magnitude(x):
    b, _, h, w = x.shape
    opts = {"device": x.device}
    rotate = torch.rand(b, 1, 1, 1, **opts) < .5
    x = torch.where(rotate, x.flip((-2, -1)), x)
    angle = (torch.rand(b, **opts) * 2 - 1) * .12
    scale = torch.empty(b, **opts).uniform_(.88, 1.12)
    flip = torch.where(torch.rand(b, **opts) < .5, -1., 1.)
    theta = torch.zeros(b, 2, 3, **opts)
    # affine_grid uses normalized coordinates; rotate about the centre in pixel coordinates.
    theta[:, 0, 0] = angle.cos() * scale * flip
    theta[:, 0, 1] = -angle.sin() * scale * h / w
    theta[:, 1, 0] = angle.sin() * scale * flip * w / h
    theta[:, 1, 1] = angle.cos() * scale
    theta[:, :, 2] = torch.empty(b, 2, **opts).uniform_(-.14, .14)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    gamma = torch.empty(b, 1, 1, 1, **opts).uniform_(.85, 1.15)
    gain = torch.empty(b, 1, 1, 1, **opts).uniform_(.90, 1.08)
    field = F.interpolate(torch.randn(b, 1, 4, 4, **opts) * .08,
                          size=(h, w), mode="bicubic", align_corners=False).exp()
    return (x.clamp_min(0).pow(gamma) * gain * field).clamp(0, 1)


def batch(datasets, mix, size, rng, device):
    # The joint mass preserves both each stage's subject weights and the overall S2 fraction.
    shares = [1.] if len(datasets) == 1 else [1. - mix, mix]
    mass = np.stack([share * data.geom_prob["train"] for share, data in zip(shares, datasets)])
    geom_index = rng.choice(len(GEOMS), p=mass.sum(axis=0))
    geom = tuple(GEOMS)[geom_index]
    stage_probs = mass[:, geom_index] / mass[:, geom_index].sum()
    counts = rng.multinomial(size, stage_probs)
    images = np.concatenate([d.draw("train", geom, n, rng) for d, n in zip(datasets, counts) if n])
    x = torch.from_numpy(images).to(device=device, dtype=torch.float32)[:, None]
    return augment_magnitude(x) * 2 - 1


def edm_loss(model, x, generator=None):
    sigma = (torch.randn(len(x), 1, 1, 1, device=x.device, generator=generator) * 1.2 - 1.2).exp()
    noisy = x + sigma * torch.randn(x.shape, device=x.device, generator=generator)
    pred = model(noisy, sigma)
    weight = (sigma.square() + .25) / (.5 * sigma).square()
    return (weight * (pred - x).square()).flatten(1).mean(1)


@torch.no_grad()
def validate(ema, data, device, size, seed, smoke):
    """Fixed validation images/noise for the loss curve. Production covers every held-out row."""
    generator = torch.Generator(device=device).manual_seed(seed)
    result = 0.
    for i, geom in enumerate(GEOMS):
        images = data.images["val", geom]
        weights = data.weights["val", geom]
        if smoke:
            ids = np.linspace(0, len(images) - 1, min(len(images), size), dtype=int)
            images, weights = images[ids], weights[ids]
            weights = weights / weights.sum()
        subtotal = 0.
        for start in range(0, len(images), size):
            x = torch.from_numpy(images[start:start + size].astype(np.float32)).to(device)[:, None]
            losses = edm_loss(ema, x * 2 - 1, generator).cpu().numpy()
            subtotal += np.dot(losses, weights[start:start + len(x)])
        result += data.geom_prob["val"][i] * subtotal
    return float(result)


@torch.inference_mode()
def render_samples(ema, path, device, seed, interrupted):
    """Unconditional form of reconstruction's update, using the identical 60 noise levels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    generator = torch.Generator(device=device).manual_seed(seed)
    schedule = sigma_schedule(60, 80., .02, device)
    fig, axes = plt.subplots(4, 6, figsize=(12, 6.5), layout="constrained")
    for i, (geom, shape) in enumerate(GEOMS.items()):
        x = torch.randn((12, 1, *shape), device=device, generator=generator) * schedule[0]
        for sigma, following in zip(schedule[:-1], schedule[1:]):
            if interrupted:
                plt.close(fig)
                raise SystemExit(75)
            denoised = ema(x, sigma)
            x = denoised + (following / sigma) * (x - denoised)
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite final samples")
        for j, image in enumerate(x[:, 0].cpu()):
            axis = axes[2 * i + j // 6, j % 6]
            axis.imshow((image + 1) / 2, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if j % 6 == 0:
                axis.set_ylabel(f"Geometry {geom}")
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(path)


def save_checkpoint(out, state):
    # Publish the new digest before replacing latest.pt. Either generation remains
    # verifiable if requeue/termination happens between the two atomic renames.
    tmp = out / "latest.pt.tmp"
    torch.save(state, tmp)
    digest = sha(tmp)
    hashes = out / "checkpoint_hashes.json"
    history = json.loads(hashes.read_text()) if hashes.exists() else {}
    history[digest] = state["step"]
    write_json(hashes, history)
    tmp.replace(out / "latest.pt")
    return digest


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, type=Path)
    parser.add_argument("--stage1", required=True, type=Path)
    parser.add_argument("--stage2", type=Path)
    parser.add_argument("--mix", type=float, default=.5)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--smoke", action="store_true", help="CPU, 20 steps, batch 4, checkpoint every 10")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 4000 if args.stage2 else 15000
    if args.lr is None:
        args.lr = 2e-5 if args.stage2 else 5e-5
    if args.smoke:
        args.steps, args.batch = 20, 4
    if not (0 <= args.mix <= 1 and args.steps > 0 and args.batch > 0 and args.lr > 0):
        parser.error("Invalid mix, steps, batch, or learning rate")
    return args


def train(args, interrupted):
    device = torch.device("cpu" if args.smoke else "cuda:0")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    d1 = Dataset(args.stage1, 1)
    datasets = [d1]
    if args.stage2:
        datasets.append(Dataset(args.stage2, 2))
    init_hash = sha(args.init)
    rodent = json.loads((SNAP / "checkpoints.json").read_text())["rodent"]
    if args.stage2:
        initial = json.loads((args.init.parent / "config.json").read_text())
        if (initial["prior_tag"] != "s1" or initial["ema_sha256"] != init_hash
                or initial["init_sha256"] != rodent["sha256"]
                or initial["manifest_sha256"]["stage1"] != d1.manifest_sha
                or (initial["smoke"] and not args.smoke)):
            raise ValueError("S2 requires the matching S1 final EMA")
        assert initial["fmri_frame_subjects"] == [] and initial["appearance_subjects"] == list("CDE")
    elif init_hash != rodent["sha256"]:
        raise ValueError("S1 requires the frozen rodent prior")
    model = StrongPrior(**rodent["model_config"])
    model.load_state_dict(load_file(str(args.init)), strict=True)
    model = model.to(device=device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.)
    out = args.out
    log = out / "train_metrics.jsonl"
    fold = datasets[-1].fold if args.stage2 else None
    config = dict(prior_tag="s2" + fold if args.stage2 else "s1", stage=len(datasets), fold=fold,
                  init_sha256=init_hash, model_config=model.config, smoke=args.smoke, steps=args.steps,
                  manifest_sha256={f"stage{i}": d.manifest_sha for i, d in enumerate(datasets, 1)},
                  appearance_subjects=d1.appearance_subjects, fmri_frame_subjects=datasets[-1].frame_subjects,
                  torch_version=str(torch.__version__),
                  backend=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  code_sha256=sha(Path(__file__)), threads=THREADS, lr=args.lr,
                  mix=args.mix, batch=args.batch, seed=args.seed)
    metrics = []
    losses = []
    start_step = 0
    latest = out / "latest.pt"
    if latest.exists():
        digest = sha(latest)
        history = json.loads((out / "checkpoint_hashes.json").read_text())
        if digest not in history:
            raise ValueError("Resume checkpoint checksum mismatch")
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        if checkpoint["config"] != config or history[digest] != checkpoint["step"]:
            raise ValueError("Resume settings, input lineage, backend, or step mismatch")
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.bit_generator.state = checkpoint["rng"]["numpy"]
        random.setstate(checkpoint["rng"]["python"])
        torch.set_rng_state(checkpoint["rng"]["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["rng"]["cuda"], device)
        start_step = checkpoint["step"]
        metrics = checkpoint["metrics"]
        losses = checkpoint["unreported_losses"]
        del checkpoint
        print(json.dumps(dict(resuming_step=start_step)), flush=True)
    write_text(log, "".join(json.dumps(v) + "\n" for v in metrics))
    report_every, save_every = (10, 10) if args.smoke else (100, 1000)
    for step in range(start_step + 1, args.steps + 1):
        lr = args.lr * min(step / 500., 1.) * (.15 + .85 * .5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        x = batch(datasets, args.mix, args.batch, rng, device)
        loss = edm_loss(model, x).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        decay = min(.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            for shadow, value in zip(ema.parameters(), model.parameters()):
                shadow.lerp_(value, 1 - decay)
        losses.append(float(loss.detach()))
        if step % report_every == 0 or step == args.steps:
            row = dict(step=step, loss=math.fsum(losses) / len(losses), grad_norm=float(grad_norm), lr=lr)
            losses.clear()
            if step % save_every == 0 or step == args.steps:
                row.update({f"stage{i}_val_loss": validate(ema, d, device, args.batch, args.seed + i, args.smoke)
                            for i, d in enumerate(datasets, 1)})
            metrics.append(row)
            with log.open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row), flush=True)
        if step % save_every == 0 or step == args.steps or interrupted:
            states = dict(numpy=rng.bit_generator.state, python=random.getstate(), torch=torch.get_rng_state(),
                          cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
            digest = save_checkpoint(out, dict(step=step, config=config, rng=states, metrics=metrics,
                                               unreported_losses=losses,
                                               model=model.state_dict(), ema=ema.state_dict(),
                                               optimizer=optimizer.state_dict()))
            print(json.dumps(dict(saved_step=step, sha256=digest)), flush=True)
            if interrupted:
                raise SystemExit(75)
    ema_path = out / "ema.safetensors"
    tmp = out / "ema.safetensors.tmp"
    save_file({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}, str(tmp))
    tmp.replace(ema_path)
    config["args"] = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    sample_path = out / "samples_final.png"
    render_samples(ema, sample_path, device, args.seed + 124, interrupted)
    config.update(ema_sha256=sha(ema_path), latest_sha256=digest,
                  samples_final_sha256=sha(sample_path))
    write_json(out / "config.json", config)
    print(json.dumps(dict(ema_sha256=config["ema_sha256"])), flush=True)


def main():
    args = parse_args()
    interrupted = []
    def on_signal(signum, frame):
        interrupted.append(signum)
    signal.signal(signal.SIGUSR1, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, interrupted)


if __name__ == "__main__":
    main()
