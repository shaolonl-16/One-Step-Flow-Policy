"""Seeded evaluation using ManiFlow's simulator wrappers and DP3 metrics."""

from collections import deque

import numpy as np
import torch

from .data import image_to_float
from .runtime import isolated_rng, seed_everything


def make_env(config):
    task = config.task
    if task.suite == "adroit":
        from .env.adroit import AdroitEnv
        env = AdroitEnv(task.env_name, use_point_cloud=config.observation.name == "pointcloud")
        if config.observation.name == "pointcloud":
            from .env.adroit_pointcloud import MujocoPointcloudWrapperAdroit
            env = MujocoPointcloudWrapperAdroit(env, task.name, use_point_crop=True)
        return env
    if task.suite == "dexart":
        from .env.dexart import DexArtEnv
        return DexArtEnv(task.env_name, use_test_set=config.evaluation.split == "unseen", num_points=task.num_points)
    raise ValueError(f"Unsupported benchmark: {task.suite}")


def seed_env(env, suite, seed):
    env.seed(seed)


def observation_tensor(history, modality, device):
    keys = ["agent_pos", "image"] if modality == "image" else ["agent_pos", "point_cloud"]
    if modality == "pointcloud" and "imagin_robot" in history[-1]:
        keys.append("imagin_robot")
    result = {}
    for key in keys:
        values = np.stack([frame[key] for frame in history])
        if key == "image":
            values = image_to_float(values)
        elif key in ("point_cloud", "imagin_robot"):
            values = values[..., :3]
        result[key] = torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=device).unsqueeze(0)
    return result


@torch.no_grad()
def evaluate_policy(policy, config, env=None, seed_callback=seed_env):
    was_training = policy.training
    policy.eval()
    owns_env = env is None
    episodes = []
    metric = "adroit_terminal_history_mean" if config.task.suite == "adroit" else "dexart_final_success"
    try:
        with isolated_rng():
            seed_everything(config.evaluation.seed)
            if owns_env:
                env = make_env(config)
            for episode in range(config.evaluation.episodes):
                seed = config.evaluation.seed + episode
                seed_everything(seed)
                seed_callback(env, config.task.suite, seed)
                obs = env.reset()
                policy.reset()
                history = deque([obs] * policy.n_obs_steps, maxlen=policy.n_obs_steps)
                goals = deque(maxlen=policy.n_obs_steps)
                total_reward, steps, done = 0.0, 0, False
                while steps < config.task.max_steps and not done:
                    inputs = observation_tensor(history, policy.modality, policy.device)
                    actions = policy.predict_action(inputs)["action"][0].cpu().numpy()
                    if not np.isfinite(actions).all():
                        raise FloatingPointError("Policy generated non-finite actions")
                    for action in actions:
                        obs, reward, done, info = env.step(action)
                        history.append(obs)
                        total_reward += float(reward)
                        steps += 1
                        if config.task.suite == "adroit":
                            goals.append(float(info["goal_achieved"]))
                        if done or steps >= config.task.max_steps:
                            break
                score = float(np.mean(goals)) if config.task.suite == "adroit" else float(env.is_success())
                episodes.append({"seed": seed, "score": score, "return": total_reward, "steps": steps})
    finally:
        policy.reset()
        policy.train(was_training)
        if owns_env and env is not None:
            env.close()
    return {"success_rate": float(np.mean([episode["score"] for episode in episodes])),
            "metric": metric, "split": config.evaluation.split,
            "num_inference_steps": policy.num_inference_steps, "warm_start_time": policy.warm_start_time,
            "episodes": episodes}
