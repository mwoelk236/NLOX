"""Adaptive sliding mode observer for the Williams-Otto reactor (Section 5.2.2).

    dx_hat/dt = f(x_hat, u) + L' ( rho(t) * tanh( (y - C x_hat) / epsilon ) ),
    rho(t)    = |y - C x_hat|  (component-wise)                                 (Eq. 24)

with L' = SMO_L (6 x 2) and epsilon = SMO_EPS. The estimates are kept in [0, 1] (mass fractions).

Output
    Baseline_Results/SMO_x1.csv, ..., SMO_x6.csv
"""
import numpy as np

import config
from baseline_common import C, run_observer, save_estimates, xhat0
from williams_otto_model import rhs

L = np.asarray(config.SMO_L, dtype=float)


def smo_rhs(t, xhat, y_k, u_k):
    x = np.clip(xhat, 0.0, 1.0)
    e = y_k - C @ x
    return rhs(x, u_k) + L @ (np.abs(e) * np.tanh(e / config.SMO_EPS))


xhat = run_observer(smo_rhs, xhat0, method='LSODA')
save_estimates('SMO', np.clip(xhat, 0.0, 1.0))
