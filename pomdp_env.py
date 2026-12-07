import gymnasium as gym
from gymnasium import spaces
import numpy as np


class NepalDisasterEnv(gym.Env):
    # Custom Environment for Resource Allocation in western Nepal, following gymnasium API.
    #
    # NEW (DQN experiments): optional damage-independent outages. With the defaults
    # (base_outage=0, regional_outage_prob=0) the environment behaves EXACTLY as before,
    # so all earlier results (greedy, PPO) still reproduce.
    #   base_outage          : each day, every zone independently goes silent with this probability
    #   regional_outage_prob : each day, with this probability a block of neighbouring zones
    #                          (regional_block x regional_block) goes silent for several days
    #   regional_duration    : (min_days, max_days) of a regional outage, inclusive

    def __init__(self, grid_size=5, base_hazard=None, equity_penalty_coef=0,
                 base_outage=0.0, regional_outage_prob=0.0,
                 regional_block=2, regional_duration=(3, 5)):
        super(NepalDisasterEnv, self).__init__()

        self.grid_size = grid_size
        self.num_zones = grid_size * grid_size

        # Action Space (choose 1 of the 25 zones to deploy primary rescue team)
        self.action_space = spaces.Discrete(self.num_zones)

        # Observation Space (-1.0 = Communication Silence (unknown state))
        # 0 to 1 = Reported disaster severity
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_zones,), dtype=np.float32)

        # Internal State - the TRUE disaster severity in each zone (unknown to agent)
        self.true_state = np.zeros(self.num_zones, dtype=np.float32)

        # Equity: days since each zone was last visited by the rescue team
        self.equity_penalty_coef = equity_penalty_coef
        self.days_since_visit = np.zeros(self.num_zones, dtype=np.float32)

        # Damage-independent outages (hidden state: days of outage remaining per zone)
        self.base_outage = base_outage
        self.regional_outage_prob = regional_outage_prob
        self.regional_block = regional_block
        self.regional_duration = regional_duration
        self.outage_timer = np.zeros(self.num_zones, dtype=np.int32)

        # Baseline hazard probabilities (falls back to random when none is provided).
        if base_hazard is not None:
            self.base_hazard = np.array(base_hazard, dtype=np.float32)
        else:
            self.base_hazard = np.random.uniform(0.01, 0.2, self.num_zones)

        self.current_step = 0
        self.max_steps = 30  # a 30-day monsoon period

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.true_state = np.zeros(self.num_zones, dtype=np.float32)
        self.days_since_visit = np.zeros(self.num_zones, dtype=np.float32)
        self.outage_timer = np.zeros(self.num_zones, dtype=np.int32)
        observation = self._get_observation()
        info = {}
        return observation, info

    def _update_outages(self):
        # Outage timers count down; a new regional outage may start. Draws random numbers
        # ONLY when regional outages are enabled, so default behaviour is unchanged.
        self.outage_timer = np.maximum(self.outage_timer - 1, 0)
        if self.regional_outage_prob > 0 and np.random.random() < self.regional_outage_prob:
            span = self.grid_size - self.regional_block + 1
            x0 = np.random.randint(0, span)
            y0 = np.random.randint(0, span)
            lo, hi = self.regional_duration
            duration = np.random.randint(lo, hi + 1)
            for dx in range(self.regional_block):
                for dy in range(self.regional_block):
                    zone = (x0 + dx) * self.grid_size + (y0 + dy)  # same indexing as the hazard grid
                    self.outage_timer[zone] = max(self.outage_timer[zone], duration)

    def step(self, action):
        self.current_step += 1

        # 1 - Transitions - Randomly trigger disasters based on baseline hazard
        disaster_triggers = np.random.random(self.num_zones) < self.base_hazard
        self.true_state[disaster_triggers] = np.random.uniform(0.5, 1.0, np.sum(disaster_triggers))

        # 1b - Damage-independent outages (hidden state)
        self._update_outages()

        # 2 - Our reward function
        reward = 0.0

        # Penalty for untreated disasters (means that lives are at risk here)
        untreated_penalty = np.sum(self.true_state) * -1.0
        reward += untreated_penalty

        # Benefits for deploying in correct zones (means that we are mitigating disasters)
        if self.true_state[action] > 0:
            reward += self.true_state[action] * 2.0  # Higher reward for saving lives in high-severity zones
            self.true_state[action] = 0.0  # Disaster mitigated in that zone
        else:
            reward -= 0.5  # Wasted resources. Penalty for deploying to a zone with no disaster.

        # 2b - Equity penalty (off by default)
        self.days_since_visit += 1
        self.days_since_visit[action] = 0
        equity_penalty = self.equity_penalty_coef * np.sum(self.days_since_visit)
        reward -= equity_penalty

        # 3 - Partial Observation - communication silence
        observation = self._get_observation()

        # 4 Checking if episode is done
        terminated = False
        truncated = self.current_step >= self.max_steps

        info = {
            "true_state": self.true_state.copy(),
            "days_since_visit": self.days_since_visit.copy(),
            "equity_penalty": float(equity_penalty),
            "outage_active": self.outage_timer > 0,
        }

        return observation, reward, terminated, truncated, info

    def _get_observation(self):
        # Transform True State into a Partially Observable State.

        obs = self.true_state.copy()

        for i in range(self.num_zones):
            # On Severe disasters (>0.7), there is an 80% chance communication fails
            if self.true_state[i] > 0.7:
                if np.random.random() < 0.80:
                    obs[i] = -1.0  # Communication silence signal

            # Add noise to normal reports, simulating report inaccuracies.
            elif obs[i] > 0:
                obs[i] = np.clip(obs[i] + np.random.normal(0, 0.1), 0.0, 1.0)

        # Damage-independent silence: an outage overrides whatever the zone would have reported
        silent = self.outage_timer > 0
        if self.base_outage > 0:
            silent = silent | (np.random.random(self.num_zones) < self.base_outage)
        obs[silent] = -1.0

        return obs
