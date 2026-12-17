"""Shared setup for model-based observers (here the analytical KKL observer).

A model-based observer is run on the same test trajectory as NLOX (test trajectory COMPARISON_TRIAL):
it receives the sampled output y_k and input u_k, held constant over each sampling interval,
starts from an initial estimate x_hat(0) drawn from the initial-condition distribution of the
simulator, and its estimates are normalized exactly like the NLOX training data.
"""
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

import config

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'NLOX'))
from nlox_core import load_raw_data, normalize, split_index, state_scaling  # noqa: E402

dt = config.DT
N = config.TRIAL_LENGTH

X, U = load_raw_data(config)
n_train = split_index(config, X.shape[0])
x_star, scale = state_scaling(config, X[:n_train, :-1])

trial = n_train + config.COMPARISON_TRIAL
x_true = X[trial]                       # (N+1, n_x), physical units
u = U[trial, :, 0]                      # (N,)
y = x_true[:N, config.OUTPUT_STATES[0]]  # sampled output y_k = x1(k t_s)

# Common initial estimate, drawn like the initial states of the simulator
_rng = np.random.default_rng(config.SEED + 1)
xhat0 = np.array([_rng.uniform(*config.X1_RANGE), _rng.uniform(*config.X2_RANGE)])


def run_observer(rhs, w0, method='LSODA'):
    """Integrate an observer with right-hand side rhs(t, w, y_k, u_k) over all sampling intervals,
    holding y_k and u_k constant on [k t_s, (k+1) t_s). Returns w_0..w_{N-1}, shape (N, len(w0))."""
    W = np.zeros((N, len(w0)))
    w = np.asarray(w0, dtype=float)
    for k in range(N):
        W[k] = w
        sol = solve_ivp(rhs, (0.0, dt), w, method=method, args=(y[k], u[k]), rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(f"Observer integration failed at step {k}: {sol.message}")
        w = sol.y[:, -1]
    return W


def save_estimates(name, xhat):
    """Save normalized estimates x_hat_0..x_hat_{N-1} to Baseline_Results/<name>_x<i>.csv."""
    os.makedirs('Baseline_Results', exist_ok=True)
    xn = normalize(xhat, x_star, scale)
    xt = normalize(x_true[:N], x_star, scale)
    for s in range(xn.shape[1]):
        np.savetxt(os.path.join('Baseline_Results', f'{name}_x{s + 1}.csv'), xn[:, s], delimiter=',')
    cut = config.TRANSIENT_CUTOFF
    rmse = np.sqrt(np.mean((xn[cut:] - xt[cut:]) ** 2, axis=0))
    print(f"{name}: test RMSE " + ", ".join(f"x{s + 1} {r:.4e}" for s, r in enumerate(rmse)))
