"""N2 (Nishant): true state """
# ok = states where only gravity and engine affects the lander

import numpy as np 
import gymnasium as gym 
import json

def collect (num_steps = 20000, seed = 0):
    env = gym.make("LunarLander-v3")
    env.action_space.seed(seed) # setting rand actions repeatable: 0, 1, 2, 3
    
    before, actions, after, dones = [], [], [], [] # list to fill the pos of lander in all three states
    # dones = basically if lander crashes or falls somewhere out of screen (~40 rows of 20,000)
    
    obs, info = env.reset(seed = seed)
    for _ in range(num_steps):
        action = env.action_space.sample()
        
        next_obs, reward, terminated, truncated, info = env.step(action) # taking ostep 
        before.append(obs.copy()) # state before action
        actions.append(action) # which engine fired
        after.append(next_obs.copy()) # state after
        dones.append(terminated or truncated) 
        
        obs = next_obs 
        
        if terminated or truncated:
            obs, info = env.reset() # episode over: start a new one
            
    return np.array(before), np.array(actions), np.array(after), np.array(dones)


def fit_velocity(before, actions, after, dones):
    # keeping only clean rows
    ok = (before[:, 6] == 0) & (before[:, 7] == 0) & (after[:, 6] == 0) & (after[:, 7] == 0) & ~dones
    b, a, n = before[ok], actions[ok], after[ok]

    main = (a == 2).astype(float)
    left = (a == 1).astype(float)
    right = (a == 3).astype(float)
    angle = b[:, 4] 
    one = np.ones(len(b))
    
    dvx = n[:, 2] - b[:, 2] # change in vx
    dvy = n[:, 3] - b[:, 3] # change in vy 
    
    X_vy = np.column_stack([one, main * np.cos(angle), left, right])
    X_vx = np.column_stack([main * np.sin(angle), left, right])
    
    coef_vy, *_ = np.linalg.lstsq(X_vy, dvy, rcond=None)
    coef_vx, *_ = np.linalg.lstsq(X_vx, dvx, rcond=None)

    print("vy: gravity, main_up, left, right =", np.round(coef_vy, 4))
    print("vx: main_side, left, right       =", np.round(coef_vx, 4))
    return coef_vx, coef_vy

# off center: push leads lander to spin
def fit_spin(before, actions, after, dones):
    ok = (before[:, 6] == 0) & (before[:, 7] == 0) & (after[:, 6] == 0) & (after[:, 7] == 0) & ~dones
    b, a, n = before[ok], actions[ok], after[ok]
    
    left = (a == 1).astype(float)
    main = (a == 2).astype(float)
    right = (a == 3).astype(float)
    
    # change in angular vel
    dspin = n[:, 5] - b[:, 5] 
    
    X_spin = np.column_stack([left, main, right])
    coef_spin, *_ = np.linalg.lstsq(X_spin, dspin, rcond = None)
    
    print("spin: left, main, right = ", np.round(coef_spin, 4))
    return coef_spin

# how much x change per step per unit of vx, and how much y change per step per unit of vy 
def fit_position(before, actions, after, dones):
    
    ok = (before[:,6] == 0) & (before[:, 7] == 0) & (after[:, 6] == 0) & (after[:, 7] == 0) & ~dones
    b, n = before[ok], after[ok]
    
    dx = n[:, 0] - b[:, 0] # change in x
    dy = n[:, 1] - b[:, 1] # change in y 
    dangle = n[:, 4] - b[:, 4] # change in angle 
    
    # change in velocity 
    
    k_x, *_     = np.linalg.lstsq(np.column_stack([n[:, 2]]), dx, rcond=None)
    k_y, *_     = np.linalg.lstsq(np.column_stack([n[:, 3]]), dy, rcond=None)      # vy
    k_angle, *_ = np.linalg.lstsq(np.column_stack([n[:, 5]]), dangle, rcond=None)  # angular velocity

    print("position: k_x, k_y, k_angle =", np.round([k_x[0], k_y[0], k_angle[0]], 5))
    return k_x[0], k_y[0], k_angle[0]    

def check_model(before, actions, after, dones, coef_vx, coef_vy, coef_spin, k):
    
    ok = (before[:, 6] == 0) & (before[:, 7] == 0) & (after[:, 6] == 0) & (after[:, 7] == 0) & ~dones
    b, a, n = before[ok], actions[ok], after[ok]
    
    main = (a == 2).astype(float)
    left = (a == 1).astype(float)
    right = (a == 3).astype(float)
    
    angle = b[:, 4]
    
    # velocity 
    vx = b[:, 2] + coef_vx[0] * np.sin(angle) * main + coef_vx[1] * left + coef_vx[2] * right 
    vy   = b[:, 3] + coef_vy[0] + coef_vy[1] * np.cos(angle) * main + coef_vy[2] * left + coef_vy[3] * right
    spin = b[:, 5] + coef_spin[0] * left + coef_spin[1] * main + coef_spin[2] * right
    
    # position using new vel
    x = b[:, 0] + k[0] * vx 
    y = b[:, 1] + k[1] * vy
    angle_next = b[:, 4] + k[2] * spin 
    
    pred = np.column_stack([x, y, vx, vy, angle_next, spin])
    true = n[:, :6]
    err = pred - true 
    
    names = ["x", "y", "vx", "vy", "angle", "spin"]
    print("\ntypical prediction error per value: ")
    for i, name in enumerate(names):
        print(f"  {name:6s} error={err[:, i].std():.5f}   typical change per step={(true[:, i] - b[:, i]).std():.5f}")
    print("\nleftover randomness per action (velocity errors):")
    for act, name in enumerate(["nothing", "left", "main", "right"]):
        r = a == act
        print(f"  {name:8s} vx={err[r, 2].std():.4f}  vy={err[r, 3].std():.4f}  spin={err[r, 5].std():.4f}")
    noise = {}
    for act, name in enumerate(["nothing", "left", "main", "right"]):
        r = a == act
        noise[name] = [float(err[r, 2].std()), float(err[r, 3].std()), float(err[r, 5].std())]   # vx, vy, spin
    return noise

def save_params(coef_vx, coef_vy, coef_spin, k, noise, path="ekf/physics_params.json"):
    params = {
        "vx": {"main_side": float(coef_vx[0]), "left": float(coef_vx[1]), "right": float(coef_vx[2])},
        "vy": {"gravity": float(coef_vy[0]), "main_up": float(coef_vy[1]), "left": float(coef_vy[2]), "right": float(coef_vy[3])},
        "spin": {"left": float(coef_spin[0]), "main": float(coef_spin[1]), "right": float(coef_spin[2])},
        "k": {"x": float(k[0]), "y": float(k[1]), "angle": float(k[2])},
        "process_noise_std": noise,   # per action: [vx, vy, spin]
    }
    with open(path, "w") as f:
        json.dump(params, f, indent=2)
    print("saved", path)
        
if __name__ == "__main__":
    before, actions, after, dones = collect()
    np.savez("data/sysid_rollouts.npz", before=before, actions=actions, after=after, dones=dones)
    coef_vx, coef_vy = fit_velocity(before, actions, after, dones)
    coef_spin = fit_spin(before, actions, after, dones)
    k = fit_position(before, actions, after, dones)
    check_model(before, actions, after, dones, coef_vx, coef_vy, coef_spin, k)
    noise = check_model(before, actions, after, dones, coef_vx, coef_vy, coef_spin, k)
    save_params(coef_vx, coef_vy, coef_spin, k, noise)