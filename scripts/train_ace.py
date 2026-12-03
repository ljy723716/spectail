"""Train the VLA-Rolling confidence estimator (ACE) for one cell on its frozen policy.

Ported from VLA-Rolling's ACE training (https://github.com/ZJU-OmniAI/VLA-Rolling,
scripts/finetune/libero_ace_finetune.py at commit 8fdc5d7). ACE model, confidence target, loss and
optimiser are upstream's (src/spectail/compare/vla_rolling_upstream/); the frozen policy and its
features are ours (see src/spectail/compare/ace_training.py). H comes from the policy and K from the
config's baseline window, so the result loads with ``serve.py --method vla_rolling``.

Changes from upstream: the frozen policy is our pi0 / pi0.5 / X-VLA checkpoint with the evaluation
input pipeline; a training pair is demonstration frame i and frame i + K, and the inherited chunk is
sampled at frame i in 10 steps from noise. Features are the VLM-prefix camera tokens (pi, all camera
slots) and the proprio component (pi0 state projection, pooled state-prompt tokens for pi0.5 LIBERO,
none for pi0.5 VLABench, X-VLA state component). Adds a VLABench demonstration reader and converts
X-VLA VLABench targets from (xyz, Euler, gripper) to EE6D.

Demonstrations: lerobot/libero (LIBERO), and the episodes of VLABench/vlabench_primitive_ft_lerobot
listed in data/vlabench_ace_episodes.txt (VLABench). The paper used 4000 steps, batch 64, lr 1e-4;
for X-VLA on LIBERO it used the estimator released by VLA-Rolling.

    python scripts/train_ace.py --config configs/pi0_vlabench.json --dataset <vlabench_primitive_ft_lerobot> \
        --output checkpoints/ace/pi0_vlabench --workers 48
    torchrun --standalone --nproc_per_node=2 scripts/train_ace.py ...      # several GPUs

Writes config.json, loss.jsonl, resume.pt (every --save-every steps) and model.pt.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from spectail.compare.ace_training import DemoReader, FrozenPolicy, demo_request
from spectail.compare.vla_rolling import FULL_STEPS, PiFeatures, XVLAFeatures
from spectail.compare.vla_rolling_upstream.ace_inputs import run_ace_forward, visual_pair_inputs
from spectail.compare.vla_rolling_upstream.ace_model import ACEModel, ACEModelConfig
from spectail.compare.vla_rolling_upstream.confidence_loss import ConfidenceLossConfig, confidence_loss
from spectail.compare.vla_rolling_upstream.confidence_target import EMAQuantileStats, absolute_risk_target
from spectail.config import load_cell
from spectail.factory import build_model

ROOT = Path(__file__).resolve().parents[1]
_READER = None


def _start_worker(dataset, bench, episodes):
    global _READER
    torch.set_num_threads(1)
    _READER = DemoReader(dataset, bench, episodes)


def _load(job):
    """(old request, new request, H demonstration actions from the old frame)."""
    episode, i, j, model, bench, H = job
    reader = _READER
    return (demo_request(reader.frame(episode, i), model, bench), demo_request(reader.frame(episode, j), model, bench),
            reader.actions(episode, i, H))


def policy_batch(policy, loaded, microbatch, steps):
    old_parts, new_parts, samples = [], [], []
    references = torch.stack([policy.reference(old, actions) for old, _, actions in loaded])
    for start in range(0, len(loaded), microbatch):
        part = loaded[start:start + microbatch]
        condition = policy.encode([x[0] for x in part])
        samples.append(policy.sample(condition, steps))
        old_parts.append(condition)
        new_parts.append(policy.encode([x[1] for x in part]))

    def join(parts):
        return {k: None if parts[0][k] is None else torch.cat([p[k] for p in parts])
                for k in ("visual_embed", "visual_mask", "proprio")}
    return join(old_parts), join(new_parts), torch.cat(samples), references


def main():
    global _READER
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path, help="LeRobot demonstrations of the benchmark")
    parser.add_argument("--episodes", type=Path, help="VLABench: list of episode files to use "
                        "(default data/vlabench_ace_episodes.txt)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=4000, help="training steps")
    parser.add_argument("--sample-steps", type=int, default=FULL_STEPS, help="denoising steps of the inherited chunk")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--microbatch", type=int, default=32, help="pairs per frozen-policy forward")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0, help="CPU processes that read and convert frames")
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--resume", action="store_true", help="continue from <output>/resume.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    distributed = "LOCAL_RANK" in os.environ
    rank, world = 0, 1
    if distributed:
        import torch.distributed as dist
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        args.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        torch.cuda.set_device(args.device)
        if args.batch_size % world:
            raise ValueError("batch size must be divisible by the number of processes")
    main_rank, local_batch = rank == 0, args.batch_size // world
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + rank)

    cell = load_cell(args.config)
    bench = "libero" if cell.benchmark == "libero_plus" else cell.benchmark
    episodes = args.episodes or (ROOT / "data" / "vlabench_ace_episodes.txt" if bench == "vlabench" else None)
    reader = _READER = DemoReader(args.dataset, bench, episodes)
    pool = None
    if args.workers:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.workers, initializer=_start_worker,
                                            initargs=(args.dataset, bench, episodes))
    model = build_model(cell, device=args.device)
    features = (XVLAFeatures if cell.model == "xvla" else PiFeatures)(model, compile_model=False)
    policy = FrozenPolicy(model, features, bench)
    H, K = model.horizon, int(cell.baselines["window"])
    L = H - K

    ace_config = asdict(ACEModelConfig(visual_dim=features.visual_dim, proprio_dim=features.proprio_dim,
                                       action_dim=features.action_dim, horizon=H, use_proprio=features.proprio_dim > 0))
    ace = ACEModel(**ace_config).to(args.device).train()
    trained = ace
    if distributed:
        from torch.nn.parallel import DistributedDataParallel
        trained = DistributedDataParallel(ace, device_ids=[torch.cuda.current_device()], find_unused_parameters=True)
    quantiles = EMAQuantileStats(L, device=args.device)
    loss_config = ConfidenceLossConfig(loss_type="smooth_l1", asymmetric=False)
    optimizer = torch.optim.AdamW(ace.parameters(), lr=args.lr, weight_decay=1e-4)
    run = dict(model=cell.model, bench=bench, H=H, K=K, L=L, config=str(args.config), dataset=str(args.dataset),
               episodes=None if episodes is None else str(episodes), steps=args.steps, sample_steps=args.sample_steps,
               batch_size=args.batch_size, microbatch=args.microbatch, seed=args.seed, world_size=world, lr=args.lr,
               weight_decay=1e-4, grad_clip=1.0, loss=asdict(loss_config), ace_config=ace_config,
               ace_parameters=sum(p.numel() for p in ace.parameters()))
    if main_rank:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "config.json").write_text(json.dumps(run, indent=2))

    first, durations = 1, []
    resume = args.output / "resume.pt"
    if args.resume and resume.is_file():
        state = torch.load(resume, map_location=args.device, weights_only=False)
        ace.load_state_dict(state["ace"])
        optimizer.load_state_dict(state["optimizer"])
        quantiles.load_state_dict(state["quantiles"])
        rng.bit_generator.state = state["rng"][rank]
        durations, first = list(state["durations"]), state["step"] + 1

    rng_before = [rng.bit_generator.state]

    def submit():
        # The next batch is drawn (and read by the workers) while the GPU trains on the current one.
        rng_before[0] = rng.bit_generator.state
        jobs = [(e, i, j, cell.model, bench, H) for e, i, j in reader.sample(rng, H, K, local_batch)]
        return jobs, None if pool is None else pool.map_async(_load, jobs, chunksize=1)

    def synchronize():
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()

    pending = submit()
    log_file = (args.output / "loss.jsonl").open("a" if first > 1 else "w") if main_rank else contextlib.nullcontext()
    with log_file as log:
        for step in range(first, args.steps + 1):
            synchronize()
            begin = time.perf_counter()
            jobs, future = pending
            loaded = future.get() if future is not None else [_load(job) for job in jobs]
            pending = submit() if step < args.steps else None
            old, new, sample, reference = policy_batch(policy, loaded, args.microbatch, args.sample_steps)
            inherited = sample[:, K:H]
            target = absolute_risk_target(inherited_action=inherited, gt_action=reference[:, K:H], stats=quantiles)
            confidence = run_ace_forward(
                trained, **visual_pair_inputs(new, old), curr_proprio=new["proprio"],
                delta_proprio=None if new["proprio"] is None else new["proprio"] - old["proprio"],
                inherited_action=inherited, last_executed_action=sample[:, K - 1], horizon=H)[:, :L]
            loss, _ = confidence_loss(confidence, target["target_confidence"], config=loss_config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ace.parameters(), 1.0)
            optimizer.step()
            synchronize()
            durations.append(time.perf_counter() - begin)
            if main_rank and (step == 1 or step % 50 == 0 or step == args.steps):
                record = dict(step=step, loss=float(loss), seconds=durations[-1],
                              confidence_mean=float(confidence.detach().mean()),
                              target_mean=float(target["target_confidence"].mean()))
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
            if args.save_every and step % args.save_every == 0 and step < args.steps:
                states = [rng_before[0]]
                if distributed:
                    states = [None] * world
                    torch.distributed.all_gather_object(states, rng_before[0])
                if main_rank:
                    torch.save(dict(step=step, ace=ace.state_dict(), optimizer=optimizer.state_dict(),
                                    quantiles=quantiles.state_dict(), rng=states, durations=durations),
                               resume.with_suffix(".tmp"))
                    resume.with_suffix(".tmp").replace(resume)
    if main_rank:
        checkpoint = dict(ace_model_state=ace.state_dict(), ace_model_config=ace_config, global_step=args.steps,
                          chunk=dict(H=H, K=K, L=L), ema_quantile_state=quantiles.state_dict(), training_config=run)
        torch.save(checkpoint, args.output / "model.tmp")
        (args.output / "model.tmp").replace(args.output / "model.pt")
        print(json.dumps(dict(model=str(args.output / "model.pt"), mean_step_seconds=float(np.mean(durations)))))
    if distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
