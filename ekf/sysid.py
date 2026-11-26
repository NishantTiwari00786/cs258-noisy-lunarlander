"""N2 (Nishant): true state """

import numpy as np 
import gymnasium as gym 

def collect (num_steps = 20000, seed = 0):
    env = gym.make("LunarLander-v3")
    env.action_space.seed(seed) # setting rand actions repeatable: 0, 1, 2, 3
    
    before, actions, after = [], [], [] # list to fill the pos of lander in all three states
    
    obs, info = env.reset(seed = seed)
    for _ in range(num_steps):
        action = env.action_space.sample()
        
        next_obs, reward, terminated, truncated, info = env.step(action) # taking ostep 
        before.append(obs.copy()) # state before action
        actions.append(action) # which engine fired
        after.append(next_obs.copy()) # state after
        
        obs = next_obs 
        
        if terminated or truncated:
            obs, info = env.reset() # episode over: start a new one
            
    return np.array(before), np.array(actions), np.array(after)

if __name__ == "__main__":
    before, actions, after = collect()
    np.savez("data/sysid_rollouts.npz", before=before, actions=actions, after=after)
    print("saved", before.shape, actions.shape, after.shape) 
