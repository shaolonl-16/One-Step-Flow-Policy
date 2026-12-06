"""Inspect data/dependencies; optionally execute a real reset and simulator step."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from .data import ExpertDataset
from .runner import make_env, seed_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["adroit_door", "adroit_hammer", "adroit_pen",
                                                         "dexart_laptop", "dexart_faucet", "dexart_bucket", "dexart_toilet"])
    parser.add_argument("--modality", choices=["pointcloud", "image"], default="pointcloud")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--env-smoke", action="store_true")
    args = parser.parse_args()
    with initialize_config_dir(config_dir=str(Path(__file__).parent / "config"), version_base="1.3"):
        config = compose(config_name="ofp", overrides=[f"task={args.task}", f"observation={args.modality}"])
    if args.data:
        config.data.path = str(args.data)
    packages = ["gym", "pytorch3d", "open3d", "termcolor"]
    packages += ["sapien", "dexart"] if config.task.suite == "dexart" else ["mujoco_py", "mj_envs", "mjrl"]
    report = {"task": args.task, "modality": args.modality, "torch": torch.__version__,
              "cuda_available": torch.cuda.is_available(),
              "packages": {name: importlib.util.find_spec(name) is not None for name in packages}}
    failures = []
    try:
        dataset = ExpertDataset(config.data.path, config.task, config.observation.name)
        sample = dataset[0]
        report["dataset"] = dataset.metadata
        report["sample_shapes"] = {key: list(value.shape) for key, value in sample["obs"].items()}
    except (OSError, KeyError, ValueError) as exc:
        failures.append(str(exc))
    if args.env_smoke:
        env = None
        try:
            env = make_env(config)
            seed_env(env, config.task.suite, 0)
            obs = env.reset()
            obs, reward, done, info = env.step(np.zeros(config.task.action_dim, dtype=np.float32))
            report["environment_smoke"] = {"reset_and_step": True, "reward": float(reward),
                                           "obs_shapes": {key: list(np.shape(value)) for key, value in obs.items()}}
        except Exception as exc:
            failures.append(f"Environment reset/step failed: {type(exc).__name__}: {exc}")
        finally:
            if env is not None:
                env.close()
    missing = [name for name, found in report["packages"].items() if not found]
    if missing:
        failures.append("Missing simulator packages: " + ", ".join(missing))
    if not report["cuda_available"]:
        failures.append("No CUDA device available for the configured simulation pipeline")
    report["failures"] = failures
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
