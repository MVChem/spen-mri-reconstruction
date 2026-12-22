"""Train the 96 x 96 SPEN magnitude priors with one GPU or torchrun."""

import argparse
import copy
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel

from fetch_artifacts import ROOT, sha256, verify_artifacts
from src.prior import StrongPrior

from .data import Batches

STARTS = {
    "simulation": "pretraining/rat_single.safetensors",
    "rodent": "pretraining/rat_ddp.safetensors",
    "phantom": "pretraining/rat_single.safetensors",
}


def arguments(world):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=["rat", *STARTS])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, help="Use a local rat EMA in SafeTensors format")
    p.add_argument("--batch", type=int, default=24, help="Microbatch per GPU")
    p.add_argument("--accumulate", type=int, help="Defaults to an effective batch of 96")
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument(
        "--stop-after", type=int, help="Stop at this step while keeping the full LR schedule"
    )
    p.add_argument("--resume", action="store_true", help="Continue the run in --out")
    args = p.parse_args()
    if args.init and args.stage == "rat":
        p.error("Rat pretraining starts from random initialization")
    if min(args.batch, args.save_every) < 1:
        p.error("Batch size and save interval must be positive")
    if args.accumulate is None:
        if 96 % (world * args.batch):
            p.error("Specify --accumulate when the microbatches do not divide 96")
        args.accumulate = 96 // (world * args.batch)
    args.steps = 5000 if args.stage == "rat" else 30000
    if args.stop_after is None:
        args.stop_after = args.steps
    if args.accumulate < 1 or not 1 <= args.stop_after <= args.steps:
        p.error("Invalid accumulation or stopping step")
    return args


def loss_per_pixel(model, clean, sigma, noise):
    prediction = model(clean + sigma * noise, sigma)
    weight = (sigma.square() + 0.5**2) / (sigma * 0.5).square()
    return weight * (prediction - clean).square()


@torch.no_grad()
def validate(model, images):
    generator = torch.Generator(device=images.device).manual_seed(20260908)
    sigma = torch.randn(len(images), 1, 1, 1, device=images.device, generator=generator)
    sigma = (sigma * 1.2 - 1.2).exp()
    noise = torch.randn(images.shape, device=images.device, generator=generator)
    total = 0.0
    for start in range(0, len(images), 32):
        block = slice(start, start + 32)
        loss = loss_per_pixel(model, images[block], sigma[block], noise[block])
        total += float(loss.flatten(1).mean(1).sum())
    return total / len(images)


def export(model, step, stage, path):
    temp = path.with_suffix(".tmp")
    save_file(
        model.state_dict(),
        str(temp),
        metadata={
            "format": "pt",
            "model_config": json.dumps(model.config),
            "training_step": str(step),
            "stage": stage,
        },
    )
    temp.replace(path)


def rng_state(device):
    # The phantom sampler uses NumPy's MT19937 stream. Preserve it across resumes.
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device),
        "numpy": (name, torch.from_numpy(keys.astype(np.int64)), pos, gaussian, cached),
    }


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"], device)
    name, keys, *tail = state["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), *tail))


def train(args, device, rank, world):
    if not args.resume and args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose an empty output directory or use --resume")
    data = Batches(args.stage, device)
    torch.manual_seed(args.seed)
    net = StrongPrior().to(device)
    init = args.init
    if args.stage != "rat" and not init:
        verify_artifacts(STARTS[args.stage])
        init = ROOT / STARTS[args.stage]
    if init:
        net.load_state_dict(load_file(str(init)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.0)
    ema = copy.deepcopy(net).eval().requires_grad_(False) if rank == 0 else None
    model = DistributedDataParallel(net, device_ids=[device.index]) if world > 1 else net
    recipe = {
        "stage": args.stage,
        "seed": args.seed,
        "steps": args.steps,
        "batch": args.batch,
        "accumulate": args.accumulate,
        "world_size": world,
        "model": net.config,
        "effective_batch": args.batch * args.accumulate * world,
        "training_manifest": data.manifest_hash,
        "init_sha256": sha256(init) if init else None,
    }
    torch.manual_seed(args.seed + 1009 * rank)
    np.random.seed(args.seed + 1009 * rank)
    start, best = 0, math.inf
    checkpoint = args.out / "latest.pt"
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["recipe"] != recipe:
            raise ValueError("Resume with the original recipe, initialization and GPU count")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if rank == 0:
            ema.load_state_dict(saved["ema"])
        start, best = saved["step"], saved["best"]
        restore_rng(saved["rng"][rank], device)
        del saved
        if start >= args.stop_after:
            raise ValueError("Run has already reached the requested step")
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
        print(json.dumps(recipe), flush=True)

    for step in range(start + 1, args.stop_after + 1):
        # Rat pretraining stops early on the same 30k-step cosine schedule.
        lr = 2e-4 * min(step / 500, 1) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * step / 30000)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for part in range(args.accumulate):
            sync = world == 1 or part == args.accumulate - 1
            with nullcontext() if sync else model.no_sync():
                clean = data.sample(args.batch)
                sigma = (torch.randn(len(clean), 1, 1, 1, device=device) * 1.2 - 1.2).exp()
                loss = loss_per_pixel(model, clean, sigma, torch.randn_like(clean)).mean()
                (loss / args.accumulate).backward()
                total += loss.detach() / args.accumulate
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if rank == 0:
            decay = min(0.9995, (1 + step) / (10 + step))
            with torch.no_grad():
                for avg, param in zip(ema.parameters(), net.parameters()):
                    avg.lerp_(param, 1 - decay)
        if step % 100 == 0 or step == args.stop_after:
            if world > 1:
                dist.all_reduce(total)
            if rank == 0:
                print(f"step {step}  lr {lr:.4g}  loss {float(total) / world:.6f}", flush=True)
        if step % args.save_every and step != args.stop_after:
            continue

        states = [rng_state(device)]
        if world > 1:
            local = states[0]
            states = [None] * world
            dist.all_gather_object(states, local)
        if rank == 0:
            value = validate(ema, data.validation)
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite validation loss")
            if value < best:
                best = value
                export(ema, step, args.stage, args.out / "best.safetensors")
            export(ema, step, args.stage, args.out / "last.safetensors")
            temp = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "recipe": recipe,
                    "step": step,
                    "best": best,
                    "rng": states,
                    "model": net.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                temp,
            )
            temp.replace(checkpoint)
            print(f"step {step}  validation {value:.6f}  best {best:.6f}", flush=True)
        if world > 1:
            dist.barrier(device_ids=[device.index])


def main():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    args = arguments(world)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA-enabled PyTorch installation")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl")
    try:
        train(args, device, dist.get_rank() if world > 1 else 0, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
