"""Williams-Otto reactor (Eq. 26), in mass fractions and dimensionless time t / tau*.

Reactions  A + B -> C (k1),  B + C -> P + E (k2),  C + P -> G (k3).
States x = [x_A, x_B, x_C, x_E, x_G, x_P], inputs u = [F_B, T_R]. Parameters are read from config.py.
The Jacobian is used by the EKF.
"""
import numpy as np

import config

K0 = np.asarray(config.K0)
EA = np.asarray(config.EA)
TAU = config.W / (config.F_A + config.F_B_MEAN)   # residence time tau* [s]


def rate_constants(T_R):
    """Arrhenius rate constants k1, k2, k3 [1/s] at reactor temperature T_R [deg C]."""
    return K0 * np.exp(-EA / (T_R + 273.15))


def rhs(x, u):
    """dx/d(t/tau*) for inputs u = [F_B, T_R]."""
    F_B, T_R = u
    k1, k2, k3 = rate_constants(T_R)
    xA, xB, xC, xE, xG, xP = x
    r1, r2, r3 = k1 * xA * xB, k2 * xB * xC, k3 * xC * xP
    D = (config.F_A + F_B) / config.W
    return TAU * np.array([
        config.F_A / config.W - D * xA - r1,
        F_B / config.W - D * xB - r1 - r2,
        -D * xC + 2 * r1 - 2 * r2 - r3,
        -D * xE + 2 * r2,
        -D * xG + 1.5 * r3,
        -D * xP + r2 - 0.5 * r3,
    ])


def jacobian(x, u):
    """d(rhs)/dx for inputs u = [F_B, T_R]."""
    F_B, T_R = u
    k1, k2, k3 = rate_constants(T_R)
    xA, xB, xC, xE, xG, xP = x
    D = (config.F_A + F_B) / config.W
    J = -D * np.eye(6)
    J[0, :3] += [-k1 * xB, -k1 * xA, 0.0]
    J[1, :3] += [-k1 * xB, -k1 * xA - k2 * xC, -k2 * xB]
    J[2, :3] += [2 * k1 * xB, 2 * k1 * xA - 2 * k2 * xC, -2 * k2 * xB - k3 * xP]
    J[2, 5] += -k3 * xC
    J[3, 1:3] += [2 * k2 * xC, 2 * k2 * xB]
    J[4, 2] += 1.5 * k3 * xP
    J[4, 5] += 1.5 * k3 * xC
    J[5, 1:3] += [k2 * xC, k2 * xB - 0.5 * k3 * xP]
    J[5, 5] += -0.5 * k3 * xC
    return TAU * J
