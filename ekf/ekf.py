"""N3 (Nishant): EKF predict/update, Jacobians, angle wrapping."""
import json 
import numpy as np 

class EKF:
    def __init__(self, sigma_x, sigma_y, sigma_angle, params_path = "ekf/physics_params.json", q_floor = 1e-3, contact_std = (0.3, 0.3, 1.0), nis_max = 11.3):
        with open(params_path) as f:
            self.p = json.load(f) # from N2
        self.R = np.diag([sigma_x**2, sigma_y**2, sigma_angle**2]) # sensor noise
        self.q_floor = q_floor
        self.contact_std = np.array(contact_std)
        self.s = np.zeros(6) # best guess
        self.P = np.eye(6) # uncertainty table 
        self.nis_max = nis_max
        
    def reset(self, obs):
        # obs is the wrapper 5 values: noisy x, noisy y, noisy angle, left leg, right leg 
        self.s = np.array([obs[0], obs[1], 0.0, 0.0, obs[2], 0.0])  # velocity is unknown so it is set to 0
        self.P = np.diag([self.R[0,0], self.R[1,1], 1.0, 1.0, self.R[2,2], 1.0])
        
    def predict(self, action, contact = False):
        
        p = self.p
        x, y, vx, vy, th, w = self.s 
        main, left, right = float(action ==2), float(action == 1), float(action == 3)
        kx, ky, ka = p["k"]["x"], p["k"]["y"], p["k"]["angle"]
        
        # move the guess forward 
        vx_n = vx + p["vx"]["main_side"] * np.sin(th) * main + p["vx"]["left"] * left + p["vx"]["right"] * right
        vy_n = vy + p["vy"]["gravity"] + p["vy"]["main_up"] * np.cos(th) * main + p["vy"]["left"] * left + p["vy"]["right"]*right
        w_n = w + p["spin"]["left"] * left + p["spin"]["main"] * main + p["spin"]["right"] * right
        x_n = x + kx * vx_n 
        y_n = y + ky * vy_n
        th_n = th + ka * w_n 
        self.s = np.array([x_n, y_n, vx_n, vy_n, th_n, w_n])
        
        # how an error in one value spreads to other 
        dvx_dth = p["vx"]["main_side"] * np.cos(th) * main # angle error: vx
        dvy_dth = -p["vy"]["main_up"] * np.sin(th) * main # angle error: vy
        F = np.eye(6)
        F[2,4] = dvx_dth
        F[3,4] = dvy_dth
        F[0,2] = kx; F[0,4] = kx * dvx_dth # x_row 
        F[1,3] = ky; F[1,4] = ky * dvy_dth # y_row
        F[4,5] = ka # angle row: angle moves by ka * spin
        
        # engine randomness
        name = ["nothing", "left", "main", "right"][action]
        sig = np.array(p["process_noise_std"][name]) + self.q_floor     # [vx, vy, spin]
        G = np.array([[kx, 0, 0], [0, ky, 0], [1, 0, 0], [0, 1, 0], [0, 0, ka], [0, 0, 1]])
        Q = G @ np.diag(sig**2) @ G.T
        
        if contact:
            Q = Q + G @ np.diag(self.contact_std**2) @ G.T
        self.P = F @ self.P @ F.T + Q 
        
    def update(self, obs):
        z = np.array([obs[0], obs[1], obs[2]])            # measured x, y, angle
        H = np.zeros((3, 6))
        H[0, 0] = 1; H[1, 1] = 1; H[2, 4] = 1             # pick x, y, angle from the state

        y = z - H @ self.s                                # surprise: measured minus predicted
        y[2] = (y[2] + np.pi) % (2 * np.pi) - np.pi       # wrap angle difference into [-pi, pi]

        S = H @ self.P @ H.T + self.R                     # how uncertain the surprise is

        # NEW: consistency check (NIS). If the surprise is far bigger than expected,
        # the filter is overconfident, so inflate P to trust the sensor again.
        nis = y @ np.linalg.inv(S) @ y
        if nis > self.nis_max:
            self.P = self.P * (nis / self.nis_max)
            S = H @ self.P @ H.T + self.R                 # recompute with the inflated P

        K = self.P @ H.T @ np.linalg.inv(S)               # Kalman gain

        self.s = self.s + K @ y                           # correct the estimate
        self.P = (np.eye(6) - K @ H) @ self.P             # uncertainty shrinks
        
    def ground_update(self, left_leg, right_leg, std=0.1):
        # zero-velocity update: a leg on the ground means no vertical motion; both legs means no spin
        idx = []
        if left_leg or right_leg:
            idx.append(3)          # state index of vy
        if left_leg and right_leg:
            idx.append(5)          # state index of spin
        if not idx:
            return                   # in the air: nothing to do
        H = np.zeros((len(idx), 6))
        for r, i in enumerate(idx):
            H[r, i] = 1              # pick those values out of the state
        y = np.zeros(len(idx)) - H @ self.s                  # "measured" 0 minus predicted
        S = H @ self.P @ H.T + np.eye(len(idx)) * std**2     # std: how firmly we believe "it's 0"
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P