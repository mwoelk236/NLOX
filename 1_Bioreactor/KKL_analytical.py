"""Model-based KKL observer of Bernard and Andrieu (2018) for the bioreactor (Section 5.1.1).

The injective map T = (T_3, T_6) solves the PDE dT/dx f(x) = kappa A T(x) + B h(x) with
kappa A = diag(-3, -6) and B = [1, 1]^T. Along the drift, xi = x1 + x2 is constant, and each
component is (with mu = (xi - x1) / xi, valid for A1 = A2 = A3 = 1)

    T_lam(x1, xi) = int_0^{x1} [ (xi - x1) s / ((xi - s) x1) ]^lam  xi / (xi - s)  ds,

evaluated by Gauss-Legendre quadrature. In x-coordinates the observer reads (Eq. 20)

    dx_hat/dt = f(x_hat) + g(x_hat) u + (dT/dx(x_hat))^{-1} B (y - x_hat_1).

Output
    Baseline_Results/KKL_analytical_x1.csv, KKL_analytical_x2.csv
"""
import numpy as np

import config
from baseline_common import run_observer, save_estimates, xhat0
from bioreactor_model import rhs

assert config.A1 == config.A2 == config.A3 == 1.0, "The closed-form T assumes A1 = A2 = A3 = 1."

_tau, _w = np.polynomial.legendre.leggauss(64)
_tau, _w = 0.5 * (_tau + 1.0), 0.5 * _w
B = np.ones(2)
EPS = 1e-6


def T_lam(x1, xi, lam):
    s = x1 * _tau
    return x1 * np.sum(_w * ((xi - x1) * s / ((xi - s) * x1)) ** lam * xi / (xi - s))


def T(x):
    x1, x2 = max(x[0], EPS), max(x[1], EPS)
    return np.array([T_lam(x1, x1 + x2, lam) for lam in config.KKL_LAMBDAS])


def dT_dx(x, h=1e-7):
    J = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        J[:, j] = (T(x + e) - T(x - e)) / (2 * h)
    return J


def observer_rhs(t, xhat, y_k, u_k):
    x = np.maximum(xhat, EPS)
    return rhs(x, u_k) + np.linalg.solve(dT_dx(x), B * (y_k - x[0]))


xhat = run_observer(observer_rhs, xhat0, method='Radau')
save_estimates('KKL_analytical', xhat)
