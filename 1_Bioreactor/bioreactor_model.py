"""Bioreactor model with Contois growth (Eq. 19), shared by the simulator and the model-based observers.

    dx1/dt = mu(x1, x2) x1 - u x1
    dx2/dt = -A3 mu(x1, x2) x1 + u (A4 - x2)
    y      = x1,            mu(x1, x2) = A1 x2 / (A2 x1 + x2)
"""
import numpy as np

import config


def growth_rate(x1, x2):
    return config.A1 * x2 / np.maximum(config.A2 * x1 + x2, 1e-12)


def f(x):
    """Drift f(x)."""
    mu = growth_rate(x[0], x[1])
    return np.array([mu * x[0], -config.A3 * mu * x[0]])


def g(x):
    """Input vector field g(x)."""
    return np.array([-x[0], config.A4 - x[1]])


def rhs(x, u):
    return f(x) + g(x) * u


def jacobian(x, u):
    """Jacobian of f(x) + g(x) u with respect to x."""
    x1, x2 = x
    denom = max(config.A2 * x1 + x2, 1e-12)
    mu = config.A1 * x2 / denom
    dmu_dx1 = -config.A1 * config.A2 * x2 / denom ** 2
    dmu_dx2 = config.A1 * config.A2 * x1 / denom ** 2
    return np.array([[mu + x1 * dmu_dx1 - u, x1 * dmu_dx2],
                     [-config.A3 * (mu + x1 * dmu_dx1), -config.A3 * x1 * dmu_dx2 - u]])
