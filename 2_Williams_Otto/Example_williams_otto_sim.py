"""Simulate the Williams-Otto reactor (Eq. 26) for training and testing the observer.

Each trajectory starts from x_A(0) ~ U[XA0_RANGE], x_B(0) = 1 - x_A(0) and zero mass fractions of
C, E, G and P. The inputs F_B ~ N(F_B_MEAN, F_B_STD^2) and T_R ~ N(T_R_MEAN, T_R_STD^2) are redrawn
every U_HOLD residence times (Table 4). With DISTURBANCE = True, F_B = F_B_MEAN + d2 with
d2 ~ N(0, D_STD^2) drawn at every sampling time (Section 5.2.3), while T_R is redrawn as before.
The applied inputs are recorded, and they are held constant over each sampling interval. Time is
in residence times tau*. Settings are read from config.py, and the data are saved in physical units.

Output
    State_Data/state_x1.csv, ..., state_x6.csv   mass fractions x_A, x_B, x_C, x_E, x_G, x_P, (N+1) x M
    State_Data/u1.csv, u2.csv                    inputs F_B [kg/s] and T_R [deg C], N x M
    State_Data/SystemTrajectories.png            all trajectories in deviation variables (Fig. 5 of the paper)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import config
from williams_otto_model import rhs

plt.rcParams['figure.dpi'] = 300
rng = np.random.default_rng(config.SEED)

dt = config.DT
N = config.TRIAL_LENGTH
M = config.N_TRAJ
steps = int(round(config.U_HOLD / dt))


def held(mean, std):
    """Normal input values redrawn every U_HOLD residence times, shape (N, M)."""
    pulses = rng.normal(mean, std, size=(-(-N // steps), M))
    return np.repeat(pulses, steps, axis=0)[:N]


if config.DISTURBANCE:
    F_B = config.F_B_MEAN + config.D_STD * rng.standard_normal((N, M))
else:
    F_B = held(config.F_B_MEAN, config.F_B_STD)
T_R = held(config.T_R_MEAN, config.T_R_STD)
U = np.stack((F_B, T_R), axis=-1)                     # (N, M, 2)

# The inputs only change at the sampling times listed here, so each piece is integrated separately
changes = np.arange(0, N, 1 if config.DISTURBANCE else steps)
bounds = np.append(changes, N)

X = np.zeros((N + 1, M, 6))
for i in range(M):
    xA0 = rng.uniform(*config.XA0_RANGE)
    x = np.array([xA0, 1.0 - xA0, 0.0, 0.0, 0.0, 0.0])
    X[0, i] = x
    for k0, k1 in zip(bounds[:-1], bounds[1:]):
        sol = solve_ivp(lambda t, x: rhs(x, U[k0, i]), (k0 * dt, k1 * dt), x, method='LSODA',
                        t_eval=np.arange(k0 + 1, k1 + 1) * dt, rtol=1e-8, atol=1e-10)
        X[k0 + 1:k1 + 1, i] = sol.y.T
        x = sol.y[:, -1]

output_folder = 'State_Data'
os.makedirs(output_folder, exist_ok=True)
for s in range(6):
    np.savetxt(os.path.join(output_folder, f'state_x{s + 1}.csv'), X[:, :, s], delimiter=',')
np.savetxt(os.path.join(output_folder, 'u1.csv'), F_B, delimiter=',')
np.savetxt(os.path.join(output_folder, 'u2.csv'), T_R, delimiter=',')

# Trajectories in deviation variables
t = np.arange(N + 1) * dt
fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
for s, ax in enumerate(axes.T.ravel()):
    ax.plot(t, X[:, :, s] - config.X_STAR[s], color='blue', linewidth=0.2)
    ax.set_ylabel(rf'${config.STATE_LABELS[s]} - {config.STATE_LABELS[s]}^*$')
    ax.set_xlim(0, t[-1])
for ax in axes[-1]:
    ax.set_xlabel(config.TIME_LABEL)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'SystemTrajectories.png'))
plt.close()
print(f"Simulated {M} trajectories; mass fractions in [{X.min():.4f}, {X.max():.4f}], "
      f"F_B in [{F_B.min():.2f}, {F_B.max():.2f}] kg/s, T_R in [{T_R.min():.1f}, {T_R.max():.1f}] deg C")
