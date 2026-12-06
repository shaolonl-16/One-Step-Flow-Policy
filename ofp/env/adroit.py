# Adapted from ManiFlow's Adroit/RRL wrappers; MIT license.
# Copyright (c) Microsoft Corporation.
# Copyright (c) Rutav Shah, Indian Institute of Technology Kharagpur.
# Copyright (c) Facebook, Inc. and its affiliates.
"""RGB/state Adroit adapter preserving the original cameras and action repeat."""

import gym
import mj_envs  # Registers the Adroit environments with Gym.
import numpy as np
from gym import spaces
from mjrl.utils.gym_env import GymEnv


class AdroitEnv(gym.Env):
    metadata = {"render.modes": ["rgb_array"], "video.frames_per_second": 10}
    CAMERAS = {"door": "top", "hammer": "top", "pen": "vil_camera"}
    STATE_SLICES = {"door": slice(4, -2), "hammer": slice(2, -7), "pen": slice(None, -6)}
    REWARD_SCALES = {"door": 1 / 20, "hammer": 1 / 100, "pen": 1 / 50}

    def __init__(self, env_name, use_point_cloud=False):
        self.task = env_name.removesuffix("-v0")
        if self.task not in self.CAMERAS:
            raise ValueError(f"Unsupported Adroit task: {env_name}")
        self._env = GymEnv(self.task + "-v0")
        self.action_space = self._env.action_space
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, (3, 84, 84), dtype=np.uint8),
            "agent_pos": spaces.Box(-np.inf, np.inf, (24,), dtype=np.float32),
        })
        if use_point_cloud:
            self.observation_space["point_cloud"] = spaces.Box(-np.inf, np.inf, (512, 6), dtype=np.float32)

    def _observation(self):
        qpos = self._env.get_env_state()["qpos"]
        state = qpos[self.STATE_SLICES[self.task]].astype(np.float32)
        image = self.render().transpose(2, 0, 1)
        return {"image": image, "agent_pos": state}

    def reset(self):
        self._env.reset()
        return self._observation()

    def step(self, action):
        reward_sum, goal_count = 0.0, 0
        # ManiFlow executes two underlying control steps for each Adroit action.
        for _ in range(2):
            _, reward, done, info = self._env.step(action)
            reward_sum += reward
            goal_count += int(info["goal_achieved"])
            if done:
                break
        info["n_goal_achieved"] = goal_count
        return self._observation(), reward_sum * self.REWARD_SCALES[self.task], done, info

    def seed(self, seed=None):
        return self._env.set_seed(seed)

    def render(self, mode="rgb_array"):
        if mode != "rgb_array":
            raise ValueError("Only rgb_array rendering is supported")
        # Preserve the inherited pixel orientation (no vertical flip).
        return self.get_mujoco_sim().render(width=84, height=84, mode="offscreen",
                                           camera_name=self.CAMERAS[self.task], device_id=0)

    def get_mujoco_sim(self):
        return self._env.env.sim

    def close(self):
        self._env.env.close()
