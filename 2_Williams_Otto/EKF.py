"""Continuous-time extended Kalman filter for the Williams-Otto reactor (Section 5.2.1).

    dx_hat/dt = f(x_hat, u) + L (y - C x_hat),   L = P C^T R^{-1},   C selects x_E and x_P
    dP/dt     = A(t) P + P A(t)^T + Q - P C^T R^{-1} C P   (Eq. 22)

with A(t) the Jacobian at the current estimate, Q = EKF_Q I_6, R = EKF_R I_2 and P(0) = EKF_P0 I_6.

Output
    Baseline_Results/EKF_x1.csv, ..., EKF_x6.csv
"""
import numpy as np

import config
from baseline_common import C, run_observer, save_estimates, xhat0
from williams_otto_model import jacobian, rhs

Q = config.EKF_Q * np.eye(6)
R_inv = np.eye(2) / config.EKF_R


def ekf_rhs(t, w, y_k, u_k):
    xhat, P = w[:6], w[6:].reshape(6, 6)
    A = jacobian(xhat, u_k)
    L = P @ C.T @ R_inv
    dxhat = rhs(xhat, u_k) + L @ (y_k - C @ xhat)
    dP = A @ P + P @ A.T + Q - P @ C.T @ R_inv @ C @ P
    return np.concatenate((dxhat, (0.5 * (dP + dP.T)).ravel()))


w0 = np.concatenate((xhat0, config.EKF_P0 * np.eye(6).ravel()))
W = run_observer(ekf_rhs, w0, method='Radau')
save_estimates('EKF', W[:, :6])
