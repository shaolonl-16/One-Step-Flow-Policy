"""Read ManiFlow/DP3 Zarr demonstrations with explicit episode selection.

Observation history and action targets share a timeline: target index
n_obs_steps - 1 is the current action, as in ManiFlow's SequenceSampler.
Only selected training episodes contribute to the normalizer or fingerprint.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


def image_to_float(image):
    """Accept HWC/CHW uint8 or float [0,1]; return CHW float [0,1]."""
    image = np.asarray(image)
    if image.shape[-1] == 3:
        image = np.moveaxis(image, -1, -3)
    if image.shape[-3] != 3:
        raise ValueError(f"Expected RGB image, got {image.shape}")
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Float RGB images must be in [0,1]; use uint8 for [0,255]")
    return image.astype(np.float32)


class LimitsNormalizer(nn.Module):
    def __init__(self, action_dim, state_dim):
        super().__init__()
        for key, dim in (("action", action_dim), ("agent_pos", state_dim), ("point_cloud", 3)):
            self.register_buffer(key + "_scale", torch.ones(dim))
            self.register_buffer(key + "_offset", torch.zeros(dim))

    @torch.no_grad()
    def fit_field(self, key, values):
        values = np.asarray(values, dtype=np.float32).reshape(-1, values.shape[-1])
        low, high = values.min(0), values.max(0)
        span = high - low
        scale = np.where(span > 1e-6, 2.0 / np.maximum(span, 1e-6), 1.0)
        offset = -(low + high) * scale / 2.0
        getattr(self, key + "_scale").copy_(torch.from_numpy(scale))
        getattr(self, key + "_offset").copy_(torch.from_numpy(offset))

    def normalize(self, key, value):
        return value * getattr(self, key + "_scale") + getattr(self, key + "_offset")

    def unnormalize(self, key, value):
        return (value - getattr(self, key + "_offset")) / getattr(self, key + "_scale")


class ExpertDataset(Dataset):
    def __init__(self, path, task, modality="pointcloud", horizon=8, n_obs_steps=2,
                 n_action_steps=4, num_demos=None, seed=0):
        import zarr
        self.path = str(Path(path).expanduser().resolve())
        if not Path(self.path).is_dir():
            raise FileNotFoundError(f"Demonstration Zarr not found: {self.path}")
        root = zarr.open_group(self.path, mode="r")
        ends = np.asarray(root["meta/episode_ends"][:])
        if ends.ndim != 1 or not np.issubdtype(ends.dtype, np.integer) or len(ends) == 0:
            raise ValueError("meta/episode_ends must be a nonempty integer vector")
        if (np.diff(np.r_[0, ends]) <= 0).any():
            raise ValueError("Episode ends must be strictly increasing")
        num_demos = task.num_demos if num_demos is None else int(num_demos)
        if not 0 < num_demos <= len(ends):
            raise ValueError(f"Requested {num_demos} demonstrations; dataset contains {len(ends)}")
        self.episode_ids = np.sort(np.random.default_rng(seed).choice(len(ends), num_demos, replace=False)).tolist()
        keys = ["state", "action"]
        keys += ["img"] if modality == "image" else ["point_cloud"]
        if modality == "pointcloud" and task.suite == "dexart":
            keys.append("imagin_robot")
        source = {key: root[f"data/{key}"] for key in keys}
        if any(array.shape[0] != ends[-1] for array in source.values()):
            raise ValueError("All data arrays must end at the last episode_ends entry")
        if source["state"].shape[1:] != (task.state_dim,) or source["action"].shape[1:] != (task.action_dim,):
            raise ValueError(f"State/action dimensions do not match {task.name}")
        if modality == "pointcloud":
            if source["point_cloud"].shape[1] != task.num_points or source["point_cloud"].shape[-1] < 3:
                raise ValueError(f"Expected {task.num_points} scene points with XYZ channels")
            if "imagin_robot" in source and source["imagin_robot"].shape[1:] != (96, 7):
                raise ValueError("DexArt imagin_robot must have shape [T,96,7]")
        self.modality = modality
        self.horizon, self.n_obs_steps = horizon, n_obs_steps
        self.episodes, self.indices = [], []
        digest = hashlib.sha256()
        starts = np.r_[0, ends[:-1]]
        for episode_id in self.episode_ids:
            start, end = starts[episode_id], ends[episode_id]
            episode = {key: np.asarray(array[start:end]) for key, array in source.items()}
            for key, array in episode.items():
                if not np.isfinite(array).all():
                    raise ValueError(f"Non-finite values in episode {episode_id}, key {key}")
                digest.update(f"{episode_id}:{key}:{array.shape}:{array.dtype}".encode())
                digest.update(np.ascontiguousarray(array).tobytes())
            local_id = len(self.episodes)
            self.episodes.append(episode)
            length = int(end - start)
            # Same padding/window endpoints as ManiFlow's SequenceSampler.
            for window_start in range(-(n_obs_steps - 1), length - horizon + n_action_steps):
                self.indices.append((local_id, window_start))
        if not self.indices:
            raise ValueError("Selected episodes are too short for the action horizon")
        self.metadata = {
            "path": self.path, "task": task.name, "modality": modality,
            "episode_ids": self.episode_ids, "num_demos": num_demos,
            "sha256": digest.hexdigest(), "num_windows": len(self.indices),
        }
        self.normalizer = LimitsNormalizer(task.action_dim, task.state_dim)
        self.normalizer.fit_field("action", np.concatenate([e["action"] for e in self.episodes]))
        if modality == "pointcloud":
            self.normalizer.fit_field("agent_pos", np.concatenate([e["state"] for e in self.episodes]))
            points = [e["point_cloud"][..., :3].reshape(-1, 3) for e in self.episodes]
            if task.suite == "dexart":
                points += [e["imagin_robot"][..., :3].reshape(-1, 3) for e in self.episodes]
            # Both sources occupy the same coordinate frame and must share a transform.
            self.normalizer.fit_field("point_cloud", np.concatenate(points))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        episode_id, start = self.indices[index]
        episode = self.episodes[episode_id]
        indices = np.clip(np.arange(start, start + self.horizon), 0, len(episode["action"]) - 1)
        obs_indices = indices[:self.n_obs_steps]
        obs = {"agent_pos": episode["state"][obs_indices].astype(np.float32)}
        if self.modality == "image":
            obs["image"] = image_to_float(episode["img"][obs_indices])
        else:
            obs["point_cloud"] = episode["point_cloud"][obs_indices, :, :3].astype(np.float32)
            if "imagin_robot" in episode:
                obs["imagin_robot"] = episode["imagin_robot"][obs_indices, :, :3].astype(np.float32)
        return {"obs": {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in obs.items()},
                "action": torch.from_numpy(episode["action"][indices].astype(np.float32))}
