"""Checkpoint, randomness and EMA utilities shared by training and evaluation."""

import json
import os
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


@contextmanager
def isolated_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


@contextmanager
def run_lock(directory):
    import fcntl
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is training in {directory}") from exc
        yield


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def update_ema(teacher, student, step, power=0.75, max_decay=0.9999):
    decay = min(max_decay, 1.0 - (1.0 + max(0, step - 1)) ** -power)
    for target, source in zip(teacher.parameters(), student.parameters(), strict=True):
        target.lerp_(source, 1.0 - decay)
    # Includes ResNet BatchNorm statistics and fitted normalizers.
    for target, source in zip(teacher.buffers(), student.buffers(), strict=True):
        target.copy_(source)
    teacher.eval()
    return decay


def to_device(batch, device):
    if isinstance(batch, dict):
        return {key: to_device(value, device) for key, value in batch.items()}
    return batch.to(device, non_blocking=True)


def top_k_summary(history, k=5):
    ranked = sorted(history, key=lambda item: (-item["success_rate"], item["epoch"]))[:k]
    return {"num_evaluations": len(history), "top_k": ranked,
            "top_k_target": k, "top_k_used": len(ranked),
            "top_k_mean": float(np.mean([item["success_rate"] for item in ranked])) if ranked else None,
            "top_k_complete": len(ranked) == k}
