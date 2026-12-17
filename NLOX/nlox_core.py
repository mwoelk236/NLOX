"""Core of the neural Luenberger observer for systems with external inputs (NLOX).

Woelk, Morris and Tang, "Neural Luenberger state observer for nonautonomous nonlinear systems",
J. Process Control 163 (2026) 103731.

The observer states follow the forward-Euler KKL dynamics with an input-affine term (Eq. 6)

    z_{k+1} = z_k + t_s ( A z_k + B y_k + omega(z_k | theta) u_k ),     z_0 = 0,

and the state estimate is x_hat_k = T_dagger(z_k | vartheta). Both omega and T_dagger are fully
connected tanh MLPs (Section 3.2). Case-specific settings live in the config.py of each case folder.
"""
import importlib.util
import os

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------------------------
# Case configuration and data
# ---------------------------------------------------------------------------------------------
def load_config(folder=None):
    """Import config.py from the case-study folder (default: the current working directory)."""
    path = os.path.join(folder or os.getcwd(), 'config.py')
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No config.py in {os.path.dirname(path)}. "
                                "Run the pipeline from a case-study folder, e.g. 1_Bioreactor/.")
    spec = importlib.util.spec_from_file_location('config', path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


def load_raw_data(cfg):
    """Simulated data in physical units: states X (M, N+1, n_x) and inputs U (M, N, n_u)."""
    X = np.stack([np.loadtxt(os.path.join('State_Data', f'state_x{i + 1}.csv'), delimiter=',')
                  for i in range(cfg.N_STATES)], axis=-1).transpose(1, 0, 2)
    U = np.stack([np.loadtxt(os.path.join('State_Data', f'u{i + 1}.csv'), delimiter=',')
                  for i in range(cfg.N_INPUTS)], axis=-1).transpose(1, 0, 2)
    return X, U


def split_index(cfg, n_traj):
    """Trajectories 0..n_train-1 are used for training, the rest for testing."""
    return int(cfg.TRAIN_FRACTION * n_traj)


def state_scaling(cfg, X_train):
    """Deviation variables x - x_star, normalized by the largest absolute deviation in the training data."""
    x_star = np.asarray(cfg.X_STAR, dtype=float)
    scale = np.max(np.abs(X_train - x_star), axis=(0, 1))
    return x_star, scale


def normalize(X, x_star, scale):
    return (X - x_star) / scale


def input_scaling(cfg, U_train):
    """Deviation inputs u - U_STAR, normalized by the largest absolute deviation in the training data."""
    u_star = np.asarray(cfg.U_STAR, dtype=float)
    scale = np.max(np.abs(U_train - u_star), axis=(0, 1))
    return u_star, scale


# ---------------------------------------------------------------------------------------------
# Networks (Section 3.2)
# ---------------------------------------------------------------------------------------------
class MLP(nn.Module):
    """Fully connected network with `hidden_layers` tanh hidden layers of `neurons` each and a linear output."""

    def __init__(self, n_in, n_out, neurons, hidden_layers):
        super().__init__()
        layers, width = [], n_in
        for _ in range(hidden_layers):
            layers += [nn.Linear(width, neurons), nn.Tanh()]
            width = neurons
        layers.append(nn.Linear(width, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class NLOX(nn.Module):
    """Observer dynamics (Eq. 6) with learned omega(z) and inverse map T_dagger(z).

    A is diagonal (A_DIAG), B is an n_z x n_y matrix. omega maps z to an n_z x n_u matrix. With
    separate_mapping=True, T_dagger consists of one network per state (Williams-Otto case). With
    anchor=True, T_dagger(z) = N(z) - N(0), so that T_dagger(0) = 0 holds exactly (equilibrium anchor).
    """

    def __init__(self, A_diag, B, n_x, n_u, dt, neurons, hidden_layers, separate_mapping=False, anchor=False):
        super().__init__()
        self.register_buffer('A_diag', torch.as_tensor(A_diag, dtype=torch.float32))
        self.register_buffer('B', torch.as_tensor(B, dtype=torch.float32))
        self.n_z = len(A_diag)
        self.n_u = n_u
        self.dt = dt
        self.anchor = anchor
        self.omega = MLP(self.n_z, self.n_z * n_u, neurons, hidden_layers)
        if separate_mapping:
            self.T_inv = nn.ModuleList([MLP(self.n_z, 1, neurons, hidden_layers) for _ in range(n_x)])
        else:
            self.T_inv = MLP(self.n_z, n_x, neurons, hidden_layers)

    def rollout(self, y, u):
        """Observer states z_0..z_{N-1} for outputs y (batch, N, n_y) and inputs u (batch, N, n_u)."""
        batch, N, _ = y.shape
        z = torch.zeros(batch, self.n_z, dtype=y.dtype, device=y.device)
        By = y @ self.B.T                                              # (batch, N, n_z)
        zs = []
        for k in range(N):
            zs.append(z)
            Omega = self.omega(z).view(batch, self.n_z, self.n_u)
            dz = self.A_diag * z + By[:, k] + torch.bmm(Omega, u[:, k].unsqueeze(-1)).squeeze(-1)
            z = z + self.dt * dz
        return torch.stack(zs, dim=1)                                  # (batch, N, n_z)

    def _T_inv(self, z):
        if isinstance(self.T_inv, nn.ModuleList):
            return torch.cat([net(z) for net in self.T_inv], dim=-1)
        return self.T_inv(z)

    def inverse_map(self, z):
        x_hat = self._T_inv(z)
        if self.anchor:
            x_hat = x_hat - self._T_inv(torch.zeros(1, self.n_z, dtype=z.dtype, device=z.device))
        return x_hat

    def forward(self, y, u):
        """State estimates x_hat_0..x_hat_{N-1}, shape (batch, N, n_x)."""
        return self.inverse_map(self.rollout(y, u))


def observer_loss(x_hat, x):
    """Empirical risk of Eq. (8): mean over trajectories and time of ||x_k - x_hat_k||^2."""
    return torch.mean(torch.sum((x - x_hat) ** 2, dim=-1))


def rmse_per_state(x_hat, x):
    return np.sqrt(np.mean((np.asarray(x_hat) - np.asarray(x)) ** 2, axis=tuple(range(np.ndim(x) - 1))))
