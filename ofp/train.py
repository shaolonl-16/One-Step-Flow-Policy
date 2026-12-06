"""Train OFP: python -m ofp.train task=adroit_door."""

import copy
import json
import math
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .data import ExpertDataset
from .policy import build_policy
from .runner import evaluate_policy, make_env
from .runtime import (atomic_json, atomic_save, isolated_rng, restore_rng, rng_state,
                      run_lock, seed_everything, to_device, top_k_summary, update_ema)


def validate_config(config):
    train, evaluation = config.training, config.evaluation
    for key in ("num_epochs", "batch_size", "gradient_accumulate_every", "checkpoint_every", "log_every"):
        if int(train[key]) < 1:
            raise ValueError(f"training.{key} must be positive")
    if train.num_workers < 0 or train.lr_warmup_steps < 0:
        raise ValueError("Workers and warmup steps must be nonnegative")
    if min(evaluation.every, evaluation.episodes, evaluation.top_k) < 1:
        raise ValueError("Evaluation frequency, episode count and top_k must be positive")
    if evaluation.split not in ("seen", "unseen"):
        raise ValueError("evaluation.split must be seen or unseen")
    if config.task.suite == "adroit" and evaluation.split != "seen":
        raise ValueError("Adroit has no DexArt seen/unseen object split")


def resume_signature(config):
    result = copy.deepcopy(OmegaConf.to_container(config, resolve=True))
    for key in ("run_dir", "resume"):
        result.pop(key, None)
    for key in ("device", "num_workers", "log_every", "checkpoint_every", "stop_after_epoch"):
        result["training"].pop(key, None)
    result["data"].pop("path", None)  # selected bytes are checked separately
    return result


def lr_multiplier(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def run(config, *, env_factory=make_env, evaluator=evaluate_policy):
    validate_config(config)
    directory = Path(config.run_dir).expanduser().resolve()
    with run_lock(directory):
        return _train(config, directory, env_factory, evaluator)


def _train(config, directory, env_factory, evaluator):
    last_path = directory / "checkpoints/last.pt"
    if not config.resume and (directory / "config.yaml").exists():
        raise FileExistsError(f"Run already exists: {directory}. Use resume=true or a new run_dir.")
    if config.resume and not last_path.exists():
        raise FileNotFoundError(f"Resume requested but no training checkpoint exists at {last_path}")
    seed_everything(config.seed)
    device = torch.device(config.training.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use training.device=cpu for small implementation checks")
    dataset = ExpertDataset(config.data.path, config.task, config.observation.name,
                            config.policy.horizon, config.policy.n_obs_steps, config.policy.n_action_steps,
                            config.data.num_demos, config.data.selection_seed)
    loader_generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=True, drop_last=False,
                        num_workers=config.training.num_workers, generator=loader_generator,
                        pin_memory=device.type == "cuda", persistent_workers=False)
    policy = build_policy(config)
    policy.normalizer.load_state_dict(dataset.normalizer.state_dict())
    policy.to(device)
    teacher = copy.deepcopy(policy).requires_grad_(False).eval()
    train = config.training
    optimizer = torch.optim.AdamW(policy.parameters(), lr=train.lr, betas=tuple(train.betas),
                                  weight_decay=train.weight_decay)
    updates_per_epoch = math.ceil(len(loader) / train.gradient_accumulate_every)
    total_steps = train.num_epochs * updates_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, train.lr_warmup_steps, total_steps))
    start_epoch, global_step, history = 0, 0, []
    restored_rng = None
    if config.resume:
        payload = torch.load(last_path, map_location="cpu", weights_only=False)
        if payload.get("kind") != "training" or payload.get("format_version") != 1:
            raise ValueError("Expected an OFP training checkpoint, not an inference export")
        if resume_signature(config) != resume_signature(OmegaConf.create(payload["config"])):
            raise ValueError("Resume configuration differs from checkpoint; keep the original training schedule and method")
        if dataset.metadata != {**payload["dataset"], "path": dataset.metadata["path"]}:
            raise ValueError("Selected demonstration bytes or episode selection differ from the checkpoint")
        policy.load_state_dict(payload["policy"])
        teacher.load_state_dict(payload["ema"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_epoch, global_step, history = payload["epoch"], payload["global_step"], payload["history"]
        loader_generator.set_state(payload["loader_rng"])
        restored_rng = payload["rng"]
    resolved = OmegaConf.to_container(config, resolve=True)
    (directory / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    atomic_json(directory / "dataset.json", dataset.metadata)
    (directory / "evaluations").mkdir(exist_ok=True)

    def summary(epoch, status):
        return {"status": status, "task": config.task.name, "modality": config.observation.name,
                "seed": config.seed, "epoch": epoch, "planned_epochs": train.num_epochs,
                "global_step": global_step, "dataset": dataset.metadata, "config": resolved,
                **top_k_summary(history, config.evaluation.top_k)}

    def save_training(epoch):
        atomic_save(last_path, {"format_version": 1, "kind": "training", "config": resolved,
                               "dataset": dataset.metadata, "epoch": epoch, "global_step": global_step,
                               "policy": policy.state_dict(), "ema": teacher.state_dict(),
                               "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                               "rng": rng_state(), "loader_rng": loader_generator.get_state(), "history": history})

    env, completed_epoch = None, start_epoch
    try:
        # Fail on missing simulator/assets before spending epochs on training.
        if config.evaluation.enabled and start_epoch < train.num_epochs:
            with isolated_rng():
                env = env_factory(config)
        if restored_rng is not None:
            restore_rng(restored_rng)
        atomic_json(directory / "summary.json", summary(start_epoch, "running"))
        with (directory / "train.jsonl").open("a") as log:
            for epoch in range(start_epoch, train.num_epochs):
                policy.train()
                optimizer.zero_grad(set_to_none=True)
                epoch_loss, samples = 0.0, 0
                for batch_index, batch in enumerate(loader):
                    batch = to_device(batch, device)
                    loss, metrics = policy.compute_loss(batch, teacher, global_step / max(1, total_steps))
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at optimizer step {global_step}")
                    group_start = (batch_index // train.gradient_accumulate_every) * train.gradient_accumulate_every
                    group_size = min(train.gradient_accumulate_every, len(loader) - group_start)
                    (loss / group_size).backward()
                    size = len(batch["action"])
                    epoch_loss += metrics["loss"] * size
                    samples += size
                    is_update = (batch_index + 1) % train.gradient_accumulate_every == 0 or batch_index + 1 == len(loader)
                    if is_update:
                        if train.max_grad_norm is not None:
                            torch.nn.utils.clip_grad_norm_(policy.parameters(), train.max_grad_norm, error_if_nonfinite=True)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        global_step += 1
                        decay = update_ema(teacher, policy, global_step, train.ema_power, train.ema_max_decay)
                        if global_step % train.log_every == 0:
                            log.write(json.dumps({"epoch": epoch + 1, "global_step": global_step,
                                                  "lr": optimizer.param_groups[0]["lr"], "ema_decay": decay, **metrics}) + "\n")
                            log.flush()
                completed_epoch = epoch + 1
                evaluated = config.evaluation.enabled and completed_epoch % config.evaluation.every == 0
                if evaluated:
                    result = evaluator(teacher, config, env=env)
                    result.update(epoch=completed_epoch, global_step=global_step)
                    atomic_json(directory / "evaluations" / f"epoch_{completed_epoch:04d}.json", result)
                    history.append({"epoch": completed_epoch, "success_rate": result["success_rate"]})
                    ranked = top_k_summary(history, config.evaluation.top_k)["top_k"]
                    if config.evaluation.save_top_k and any(item["epoch"] == completed_epoch for item in ranked):
                        atomic_save(directory / "checkpoints" / f"top_epoch_{completed_epoch:04d}.pt",
                                    {"format_version": 1, "kind": "inference", "config": resolved,
                                     "dataset": dataset.metadata, "epoch": completed_epoch,
                                     "global_step": global_step, "ema": teacher.state_dict()})
                        keep = {f"top_epoch_{item['epoch']:04d}.pt" for item in ranked}
                        for path in (directory / "checkpoints").glob("top_epoch_*.pt"):
                            if path.name not in keep:
                                path.unlink()
                stopping = train.stop_after_epoch is not None and completed_epoch >= train.stop_after_epoch
                if evaluated or completed_epoch % train.checkpoint_every == 0 or completed_epoch == train.num_epochs or stopping:
                    save_training(completed_epoch)
                status = "complete" if completed_epoch == train.num_epochs else ("interrupted" if stopping else "running")
                report = summary(completed_epoch, status)
                atomic_json(directory / "summary.json", report)
                print(f"epoch {completed_epoch}/{train.num_epochs}, loss {epoch_loss / samples:.6f}, step {global_step}", flush=True)
                if stopping:
                    break
        report = summary(completed_epoch, "complete" if completed_epoch == train.num_epochs else "interrupted")
        atomic_json(directory / "summary.json", report)
        return report
    except BaseException as exc:
        atomic_json(directory / "summary.json", {**summary(completed_epoch, "failed"), "error": str(exc)})
        raise
    finally:
        if env is not None:
            env.close()


@hydra.main(version_base="1.3", config_path="config", config_name="ofp")
def main(config):
    run(config)


if __name__ == "__main__":
    main()
