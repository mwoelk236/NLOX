"""Simulate the constant-volume bioreactor (Eq. 19) for training and testing the observers.

Each trajectory starts from x(0) ~ U[X1_RANGE] x U[X2_RANGE]. The input u (dilution rate) is drawn
from a log-normal distribution with mean U_MEAN and standard deviation U_STD and held for U_HOLD
seconds. With DISTURBANCE = True, the input becomes u + d1 (Eq. 25): at every sampling time an
increment drawn from N(0, D_STD^2) is added to d1, d1 restarts when a new input value is drawn, and
u + d1 is kept nonnegative. The applied input u + d1 is recorded, so the observers receive the perturbed input. Inputs are held
constant over each sampling interval. Settings are read from config.py, and the data are saved in
physical units.

Output
    State_Data/state_x1.csv, state_x2.csv   states, (N+1) x M
    State_Data/u1.csv                       applied input (u, or u + d1), N x M
    State_Data/SystemTrajectories.png       all trajectories in deviation variables
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import config
from bioreactor_model import rhs

plt.rcParams['figure.dpi'] = 300
rng = np.random.default_rng(config.SEED)

dt = config.DT
N = config.TRIAL_LENGTH
M = config.N_TRAJ
t_eval = np.arange(N + 1) * dt


def system_input():
    """Log-normal input with mean U_MEAN and standard deviation U_STD, redrawn every U_HOLD seconds."""
    sigma_log = np.sqrt(np.log(1 + config.U_STD ** 2 / config.U_MEAN ** 2))
    mu_log = np.log(config.U_MEAN) - 0.5 * sigma_log ** 2
    steps = int(round(config.U_HOLD / dt))
    n_pulses = -(-N // steps)
    pulses = rng.lognormal(mu_log, sigma_log, size=(n_pulses, M))
    u = np.repeat(pulses, steps, axis=0)[:N]
    if config.DISTURBANCE:
        # d1 accumulates N(0, D_STD^2) increments and restarts with every new input value
        increments = config.D_STD * rng.standard_normal((n_pulses, steps, M))
        u = u + np.cumsum(increments, axis=1).reshape(n_pulses * steps, M)[:N]
        u = np.maximum(u, 0.0)   # the dilution rate stays nonnegative
    return u


u = system_input()
X = np.zeros((N + 1, M, 2))

for i in range(M):
    x0 = [rng.uniform(*config.X1_RANGE), rng.uniform(*config.X2_RANGE)]
    sol = solve_ivp(lambda t, x: rhs(x, u[min(int(t / dt), N - 1), i]), (0.0, N * dt), x0,
                    method='RK45', t_eval=t_eval, max_step=dt, rtol=1e-8, atol=1e-10)
    X[:, i] = sol.y.T

output_folder = 'State_Data'
os.makedirs(output_folder, exist_ok=True)
np.savetxt(os.path.join(output_folder, 'state_x1.csv'), X[:, :, 0], delimiter=',')
np.savetxt(os.path.join(output_folder, 'state_x2.csv'), X[:, :, 1], delimiter=',')
np.savetxt(os.path.join(output_folder, 'u1.csv'), u, delimiter=',')

# Trajectories in deviation variables (Fig. 2 of the paper)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for s, ax in enumerate(axes):
    ax.plot(t_eval, X[:, :, s] - config.X_STAR[s], color='blue', linewidth=0.3)
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(rf'$x_{s + 1} - x_{s + 1}^*$')
    ax.set_xlim(0, N * dt)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'SystemTrajectories.png'))
plt.close()
print(f"Simulated {M} trajectories; x1 in [{X[:, :, 0].min():.4f}, {X[:, :, 0].max():.4f}], "
      f"x2 in [{X[:, :, 1].min():.4f}, {X[:, :, 1].max():.4f}], u in [{u.min():.3f}, {u.max():.3f}]")
