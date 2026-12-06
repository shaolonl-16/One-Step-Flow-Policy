"""Stateful receding-horizon OFP policy with one network evaluation per step."""

import torch
from torch import nn

from .data import LimitsNormalizer
from .dit import IntervalDiT
from .encoders import ImageEncoder, PointCloudEncoder, augment_images
from .objective import LossConfig, compute_loss


def shift_action_chunk(action, executed):
    if not 0 < executed < action.shape[1]:
        raise ValueError("Executed action count must lie between zero and the chunk horizon")
    return torch.cat((action[:, executed:], action[:, -1:].expand(-1, executed, -1)), dim=1)


class OFPPolicy(nn.Module):
    def __init__(self, task, observation, horizon=8, n_obs_steps=2, n_action_steps=4,
                 num_inference_steps=1, warm_start_time=0.15, model=None, loss=None):
        super().__init__()
        if not 1 <= n_obs_steps <= horizon or not 1 <= n_action_steps <= horizon - n_obs_steps + 1:
            raise ValueError("Invalid observation/action horizons")
        if num_inference_steps < 1 or not 0 <= warm_start_time < 1:
            raise ValueError("Invalid inference steps or warm-start time")
        self.horizon, self.n_obs_steps, self.n_action_steps = horizon, n_obs_steps, n_action_steps
        self.action_dim = task.action_dim
        self.modality = observation.name
        self.num_inference_steps, self.warm_start_time = num_inference_steps, warm_start_time
        self.augmentation = dict(observation.get("augmentation", {}))
        if self.modality == "pointcloud":
            self.obs_encoder = PointCloudEncoder(task.state_dim, n_obs_steps, observation.num_tokens)
        elif self.modality == "image":
            self.obs_encoder = ImageEncoder(task.state_dim, n_obs_steps)
        else:
            raise ValueError(f"Unsupported observation modality: {self.modality}")
        self.model = IntervalDiT(task.action_dim, horizon, self.obs_encoder.output_dim,
                                 self.obs_encoder.output_tokens, **dict(model or {}))
        self.normalizer = LimitsNormalizer(task.action_dim, task.state_dim)
        self.loss_config = LossConfig(**dict(loss or {}))
        self._previous_action = None  # normalized full chunk; never checkpoint episode state

    @property
    def device(self):
        return next(self.parameters()).device

    def reset(self):
        self._previous_action = None

    def prepare_observations(self, obs, augment=False):
        result = {"agent_pos": self.normalizer.normalize("agent_pos", obs["agent_pos"][:, :self.n_obs_steps].float())}
        if result["agent_pos"].shape[1] != self.n_obs_steps:
            raise ValueError(f"Expected {self.n_obs_steps} history frames")
        if self.modality == "image":
            result["image"] = obs["image"][:, :self.n_obs_steps].float()
            if augment and self.augmentation:
                result["image"] = augment_images(result["image"], **self.augmentation)
        else:
            for key in ("point_cloud", "imagin_robot"):
                if key in obs:
                    result[key] = self.normalizer.normalize("point_cloud", obs[key][:, :self.n_obs_steps, ..., :3].float())
        return result

    def encode_observations(self, obs):
        return self.obs_encoder(obs)

    def compute_loss(self, batch, teacher, progress=0.0):
        return compute_loss(self, teacher, batch, progress)

    @torch.no_grad()
    def predict_action(self, obs, *, generator=None):
        condition = self.encode_observations(self.prepare_observations(obs))
        noise = torch.randn(len(condition), self.horizon, self.action_dim,
                            device=condition.device, dtype=condition.dtype, generator=generator)
        start_time = 0.0
        x = noise
        previous = self._previous_action
        if self.warm_start_time > 0 and previous is not None:
            if previous.shape != noise.shape or previous.device != noise.device:
                raise ValueError("Call policy.reset() when starting a new rollout or changing batch/device")
            start_time = self.warm_start_time
            x = noise.lerp(shift_action_chunk(previous, self.n_action_steps), start_time)
        dt = (1.0 - start_time) / self.num_inference_steps
        for step in range(self.num_inference_steps):
            x = x + dt * self.model(x, start_time + step * dt, dt, condition)
        self._previous_action = x.detach()
        action = self.normalizer.unnormalize("action", x)
        start = self.n_obs_steps - 1
        return {"action": action[:, start:start + self.n_action_steps], "action_pred": action}


def build_policy(config):
    return OFPPolicy(config.task, config.observation, **dict(config.policy))
