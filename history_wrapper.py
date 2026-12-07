"""Silence-history features for DQN.

Turns the raw 25-zone observation into a feature vector built ONLY from what the agent
has itself seen (no hidden information):
    o : today's report (-1 if silent)
    k : consecutive days the zone has been silent        (divided by T)
    l : the last severity the zone actually reported
    d : days since the team last visited the zone        (divided by T)

Modes (the three DQN variants in the report):
    "obs"    -> [o]            25 inputs
    "obs_ld" -> [o, l, d]      75 inputs
    "full"   -> [o, k, l, d]  100 inputs   (only this one has the silence-duration feature k)
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

DIMS = {"obs": 1, "obs_ld": 3, "full": 4}


class HistoryWrapper(gym.Wrapper):
    def __init__(self, env, mode="full"):
        super().__init__(env)
        assert mode in DIMS, f"mode must be one of {list(DIMS)}"
        self.mode = mode
        self.n = env.unwrapped.num_zones
        self.T = env.unwrapped.max_steps
        self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                            shape=(self.n * DIMS[mode],), dtype=np.float32)
        self._clear()

    def _clear(self):
        self.k = np.zeros(self.n, dtype=np.float32)
        self.l = np.zeros(self.n, dtype=np.float32)
        self.d = np.zeros(self.n, dtype=np.float32)

    def _features(self, obs):
        o = obs.astype(np.float32)
        k = np.minimum(self.k / self.T, 1.0)
        d = np.minimum(self.d / self.T, 1.0)
        if self.mode == "obs":
            parts = [o]
        elif self.mode == "obs_ld":
            parts = [o, self.l, d]
        else:
            parts = [o, k, self.l, d]
        return np.concatenate(parts).astype(np.float32)

    def _update(self, obs, action=None):
        silent = obs == -1.0
        self.k = np.where(silent, self.k + 1, 0).astype(np.float32)
        self.l = np.where(silent, self.l, obs).astype(np.float32)
        if action is not None:
            self.d = self.d + 1
            self.d[action] = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._clear()
        self._update(obs)
        return self._features(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._update(obs, int(action))
        return self._features(obs), reward, terminated, truncated, info
