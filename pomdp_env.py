import gymnasium as gym
from gymnasium import spaces
import numpy as np

class NepalDisasterEnv(gym.Env): 
    # Custom Environment for Resource Allocation in western Nepal, following gymnasium API

    def __init__(self, grid_size=5, base_hazard=None, equity_penalty_coef=0.01):
        super(NepalDisasterEnv, self).__init__()

        self.grid_size = grid_size
        self.num_zones = grid_size * grid_size

        #Action Space (choose 1 of the 25 zones to deply primary rescue team)
        self.action_space = spaces.Discrete(self.num_zones)

        #Observation Space (-1.0 = Communication Silence (unknown state))
        # 0 to 1 = Reported disaster severity
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_zones,), dtype=np.float32)

        #Internal State - the TRUE disaster severity in each zone (unknown to agent)
        self.true_state = np.zeros(self.num_zones, dtype=np.float32)

        # Equity: days since each zone was last visited by the rescue team
        self.equity_penalty_coef = equity_penalty_coef
        self.days_since_visit = np.zeros(self.num_zones, dtype=np.float32)


        #Baseline hazard probabilities (falls back to random when none is provided).
        if base_hazard is not None: 
            self.base_hazard = np.array(base_hazard, dtype=np.float32)
        else:
            self.base_hazard = np.random.uniform(0.01,0.2, self.num_zones)

        self.current_step = 0 
        self.max_steps = 30 # Example, a 30-day monsoon period

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.true_state = np.zeros(self.num_zones, dtype=np.float32)
        self.days_since_visit = np.zeros(self.num_zones, dtype=np.float32)
        observation = self._get_observation()
        info = {}
        return observation, info
    
    def step(self, action):
        self.current_step +=1

        #1 - Transitions - Randomly trigger disasters based on baseline hazard
        disaster_triggers = np.random.random(self.num_zones) < self.base_hazard
        self.true_state[disaster_triggers] = np.random.uniform(0.5, 1.0, np.sum(disaster_triggers))

        #2 - Our reward function
        reward = 0.0

        # Penalty for untreated disasters (means that lives are at risk here)
        untreated_penalty = np.sum(self.true_state) * -1.0
        reward += untreated_penalty

        #Benefits for deploying in correct zones (means that we are mitigating disasters)
        if self.true_state[action] > 0: 
            reward += self.true_state[action] * 2.0 # Higher reward for saving lives in high-severity zones
            self.true_state[action] = 0.0 # Disaster mitigated in that zone

        else:
            reward -= 0.5 # Wasted resources. This is the penalty for deploying to a zone with no disaster.

        #2b - Equity penalty: every zone gets one day more neglected, the visited zone resets to 0,
        # and the reward is reduced by (coef x total days of neglect) so remote zones are not abandoned.
        self.days_since_visit += 1
        self.days_since_visit[action] = 0
        equity_penalty = self.equity_penalty_coef * np.sum(self.days_since_visit)
        reward -= equity_penalty

        #3 - Partial Observation - Implementing communication silence
        observation = self._get_observation()

        # 4 Checking if episode is done
        terminated = False
        trunacated = self.current_step >= self.max_steps

        info = {
            "true_state": self.true_state.copy(),
            "days_since_visit": self.days_since_visit.copy(),
            "equity_penalty": float(equity_penalty),
        }

        return observation, reward, terminated, trunacated, info 

    def _get_observation(self):
        # Transform True State into a Partially Observable State.
        
        obs = self.true_state.copy()

        for i in range(self.num_zones):
            # On Severe disasters (>0.7), there is an 80% chance communication fails 
            if self.true_state[i] > 0.7:
                if np.random.random() < 0.80:
                    obs[i] = -1.0 # Communication silence signal
                
            # Add noise to normal reports, simulating report inaccuracies. 
            elif obs[i] > 0: 
                obs[i] = np.clip(obs[i] + np.random.normal(0, 0.1), 0.0, 1.0)

        
        return obs
