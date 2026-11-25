"""N1 (Nishant): noisy sensor wrapper. Obs = noisy x, y, angle + 2 leg flags; info["true_state"] = original 8 values."""


# wrapper to store the noise standard dev (x, y, angle), create a default random gen, and declaring new observation space (shape 5)

import numpy as np
import gymnasium as gym 

class NoisySensorWrapper(gym.Wrapper):
    def __init__(self, env, sigma_x, sigma_y, sigma_angle): 
        super().__init__(env)
        # calling parent class init with env 
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        self.sigma_angle = sigma_angle 
        
        # default random generator 
        self.rng = np.random.default_rng()
        low = np.array([-np.inf, -np.inf, -np.inf, 0, 0], dtype = np.float32)
        high = np.array([np.inf, np.inf, np.inf, 1, 1], dtype = np.float32)
        self.observation_space = gym.spaces.Box(low = low, high = high, dtype = np.float32)
        
     # 0 x = 1 = y, 2 = vx, 3 = vy, 4 = angle, 5 = angular velocity, 6 = left leg, 7 = left leg, vx = horizontal vel, vy = vertical velocity  
    # takes 8 true values and return the 5 that agent sees
    def _make_noisy(self, true_obs):
        noisy_x = true_obs[0] + self.rng.normal(0, self.sigma_x)
        noisy_y = true_obs[1] + self.rng.normal(0, self.sigma_y)
        noisy_angle = true_obs[4] + self.rng.normal(0, self.sigma_angle)
        left_leg = true_obs[6] 
        right_leg = true_obs[7] 
        
        return np.array([noisy_x, noisy_y, noisy_angle, left_leg, right_leg], dtype = np.float32)
    
    # 
    def reset(self, *, seed = None, options = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed = seed, options = options)   
        info["true_state"] = obs.copy()     # storing copy of true values
        return self._make_noisy(obs), info         # giving agent noisy version
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["true_state"] = obs.copy()
        return self._make_noisy(obs), reward, terminated, truncated, info
    
    
        
        
        
        
        
        