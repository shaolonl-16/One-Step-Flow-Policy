"""OFP equations (4)--(12). Times run from noise (0) to expert actions (1).

The network takes (t, dt), where dt = r - t, rather than absolute (t, r).
Teacher calls and all regression targets are detached; no JVP is needed.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LossConfig:
    consistency_fraction: float = 0.2
    guidance_fraction: float = 0.1  # fraction of the FLOW sub-batch
    guidance_weight: float = 0.05
    condition_dropout: float = 0.1
    flow_time_distribution: str = "beta"
    consistency_time_distribution: str = "beta"
    beta_alpha: float = 1.0
    beta_beta: float = 1.5
    interval_logit_mean: float = -0.2
    interval_logit_std: float = 1.0
    min_interval: float = 0.01
    contraction_power: float = 8.0
    contraction_floor: float = 0.025

    def __post_init__(self):
        if not 0 <= self.consistency_fraction < 1:
            raise ValueError("consistency_fraction must be in [0, 1)")
        if not 0 <= self.guidance_fraction <= 1 or self.guidance_weight < 0:
            raise ValueError("Invalid guidance fraction or weight")
        if not 0 <= self.condition_dropout < 1:
            raise ValueError("condition_dropout must be in [0, 1)")
        if self.guidance_weight and not self.condition_dropout:
            raise ValueError("Self-guidance requires unconditional training via condition dropout")
        if not 0 < self.min_interval < 1 or self.contraction_power <= 0:
            raise ValueError("Invalid interval or contraction power")
        if not 0 <= self.contraction_floor <= 1:
            raise ValueError("contraction_floor must be in [0, 1]")
        if min(self.beta_alpha, self.beta_beta, self.interval_logit_std) <= 0:
            raise ValueError("Distribution parameters must be positive")


def expand_time(t: Tensor) -> Tensor:
    return t.reshape(-1, 1, 1)


def interpolate(noise: Tensor, action: Tensor, t: Tensor) -> Tensor:
    return noise.lerp(action, expand_time(t))


def contraction(progress: float, config: LossConfig) -> float:
    """Polynomial rho; progress is the fraction of planned optimizer steps."""
    if not 0 <= progress <= 1:
        raise ValueError("Training progress must be in [0, 1]")
    return config.contraction_floor + (1 - config.contraction_floor) * (1.0 - progress) ** config.contraction_power


def sample_time(n: int, reference: Tensor, distribution: str, config: LossConfig) -> Tensor:
    if distribution == "uniform":
        return torch.rand(n, device=reference.device, dtype=reference.dtype)
    if distribution == "beta":
        return torch.distributions.Beta(
            reference.new_tensor(config.beta_alpha), reference.new_tensor(config.beta_beta)
        ).sample((n,))
    raise ValueError(f"Unknown time distribution: {distribution}")


def sample_intervals(n: int, reference: Tensor, progress: float, config: LossConfig):
    t = sample_time(n, reference, config.consistency_time_distribution, config)
    t = t * (1 - config.min_interval)
    raw_dt = torch.sigmoid(
        torch.randn_like(t) * config.interval_logit_std + config.interval_logit_mean
    )
    dt = (config.min_interval + (1 - config.min_interval) * raw_dt).minimum(1 - t)
    m = t + dt * torch.rand_like(t) * contraction(progress, config)
    return t, t + dt, m


def consistency_target(action, noise, t, r, m, teacher_velocity):
    """Eq. (4), rearranged to avoid subtracting nearly equal noisy states."""
    fraction = expand_time((m - t) / (r - t))
    return (fraction * (action - noise) + (1 - fraction) * teacher_velocity).detach()


def guidance_target(prediction, unconditional_velocity, conditional_velocity):
    """Eq. (10): gradient descent moves prediction toward conditional velocity."""
    return (prediction - (unconditional_velocity - conditional_velocity)).detach()


def per_sample_mse(prediction, target):
    return (prediction - target).square().flatten(1).mean(1)


def compute_loss(policy, teacher, batch, progress: float):
    config = policy.loss_config
    action = policy.normalizer.normalize("action", batch["action"])
    obs = policy.prepare_observations(batch["obs"], augment=policy.training)
    condition = policy.encode_observations(obs)
    # The EMA copy includes the observation encoder, not just the velocity head.
    teacher.eval()
    with torch.no_grad():
        teacher_condition = teacher.encode_observations(obs)

    batch_size = len(action)
    n_consistency = int(batch_size * config.consistency_fraction)
    n_flow = batch_size - n_consistency  # no samples lost to independent rounding
    drop = torch.rand(batch_size, device=action.device) < config.condition_dropout
    noise = torch.randn_like(action)
    t_flow = sample_time(n_flow, action, config.flow_time_distribution, config)
    x_flow = interpolate(noise[:n_flow], action[:n_flow], t_flow)
    flow_prediction = policy.model(x_flow, t_flow, torch.zeros_like(t_flow), condition[:n_flow], drop[:n_flow])
    flow_errors = per_sample_mse(flow_prediction, action[:n_flow] - noise[:n_flow])
    loss = flow_errors.sum() / batch_size
    consistency_loss = action.new_zeros(())
    if n_consistency:
        t, r, m = sample_intervals(n_consistency, action, progress, config)
        a, eps = action[n_flow:], noise[n_flow:]
        with torch.no_grad():
            velocity = teacher.model(
                interpolate(eps, a, m), m, r - m,
                teacher_condition[n_flow:], drop[n_flow:],
            )
            target = consistency_target(a, eps, t, r, m, velocity)
        prediction = policy.model(interpolate(eps, a, t), t, r - t, condition[n_flow:], drop[n_flow:])
        errors = per_sample_mse(prediction, target)
        consistency_loss = errors.mean()
        loss = loss + errors.sum() / batch_size

    guidance_loss = action.new_zeros(())
    n_guidance = int(n_flow * config.guidance_fraction)
    if config.guidance_weight and config.guidance_fraction:
        n_guidance = max(1, n_guidance)
        # Guidance is conditional even if the anchoring example was dropped.
        t = t_flow[:n_guidance]
        x = x_flow[:n_guidance]
        prediction = policy.model(x, t, 1 - t, condition[:n_guidance])
        with torch.no_grad():
            endpoint = x + expand_time(1 - t) * prediction
            t_prime = torch.rand_like(t)
            renoised = interpolate(torch.randn_like(endpoint), endpoint, t_prime)
            teacher_obs = teacher_condition[:n_guidance]
            conditional = teacher.model(renoised, t_prime, torch.zeros_like(t_prime), teacher_obs)
            unconditional = teacher.model(
                renoised, t_prime, torch.zeros_like(t_prime), teacher_obs,
                torch.ones(n_guidance, dtype=torch.bool, device=action.device),
            )
            target = guidance_target(prediction, unconditional, conditional)
        guidance_loss = per_sample_mse(prediction, target).mean()
        loss = loss + config.guidance_weight * guidance_loss

    metrics = {
        "loss": loss.detach().item(),
        "flow_loss": flow_errors.mean().detach().item(),
        "consistency_loss": consistency_loss.detach().item(),
        "guidance_loss": guidance_loss.detach().item(),
        "rho": contraction(progress, config),
        "flow_samples": n_flow,
        "consistency_samples": n_consistency,
        "guidance_samples": n_guidance if config.guidance_weight else 0,
    }
    return loss, metrics
