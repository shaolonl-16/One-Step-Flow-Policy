"""Evaluate a checkpoint without loading demonstrations or fitting statistics."""

import argparse
import hashlib
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .policy import build_policy
from .runner import evaluate_policy
from .runtime import atomic_json
from .train import validate_config


def load_policy(checkpoint, device="cuda:0"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1 or "ema" not in payload:
        raise ValueError("Expected an OFP checkpoint with EMA weights and saved normalizer")
    config = OmegaConf.create(payload["config"])
    policy = build_policy(config)
    policy.load_state_dict(payload["ema"], strict=True)
    return policy.to(device).eval(), config, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--nfe", type=int, default=None)
    parser.add_argument("--warm-start-time", type=float, default=None)
    parser.add_argument("--split", choices=["seen", "unseen"], default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    policy, config, payload = load_policy(args.checkpoint, args.device)
    config.evaluation.episodes = args.episodes
    config.evaluation.seed = args.seed
    if args.split is not None:
        config.evaluation.split = args.split
    validate_config(config)
    if args.nfe is not None:
        if args.nfe < 1:
            parser.error("--nfe must be positive")
        policy.num_inference_steps = args.nfe
    if args.warm_start_time is not None:
        if not 0 <= args.warm_start_time < 1:
            parser.error("--warm-start-time must be in [0,1)")
        policy.warm_start_time = args.warm_start_time
    result = evaluate_policy(policy, config)
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    result.update(task=config.task.name, modality=config.observation.name,
                  checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest.hexdigest(),
                  checkpoint_epoch=payload["epoch"], training_seed=config.seed,
                  dataset=payload["dataset"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print(f"{config.task.name}: {result['success_rate']:.3f} ({result['metric']})")


if __name__ == "__main__":
    main()
