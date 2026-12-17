"""Train the NLOX observer (Algorithm 1) and evaluate it on the test trajectories.

Run from a case-study folder (it reads config.py and State_Data/ there).

1. Trajectories are split into training and test sets (TRAIN_FRACTION for training). States are
   shifted to deviation variables x - X_STAR and normalized by the largest absolute deviation in
   the training data; the outputs y are the normalized measured states.
2. For every batch of training trajectories, the observer (Eq. 6) is rolled out from z_0 = 0 with
   the current omega network, the state estimates T_dagger(z_k) are computed, and both networks
   are updated together by backpropagation of the loss in Eq. (8) through the whole rollout. One
   epoch is one pass over all training trajectories. Two settings are provided (TRAINING_MODE):
       paper  RMSprop, one trajectory per update, eta = 1e-5, 200 epochs (Algorithm 1)
       fast   mini-batches of trajectories, Adam, cosine-decaying learning rate (default)
3. After training, the observer is run on all test trajectories.

Output
    NLOX_Model/nlox.pt                    trained network parameters
    NLOX_Model/scaling.csv                X_STAR and normalization scale of every state
    NLOX_Results/xhat_x1.csv, ...         normalized state estimates on the test trajectories (N x M_test)
    NLOX_Results/x_x1.csv, ...            normalized true states on the test trajectories (N x M_test)
    NLOX_Results/training_loss.png        training and test loss per epoch
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from nlox_core import (NLOX, input_scaling, load_config, load_raw_data, normalize, observer_loss,
                       rmse_per_state, split_index, state_scaling)

plt.rcParams['figure.dpi'] = 150
cfg = load_config()
torch.manual_seed(cfg.SEED)
rng = np.random.default_rng(cfg.SEED)
torch.set_num_threads(1)

#############################################################################################################################################################################################
#Data: normalized states, outputs and inputs, split by trajectory
X, U = load_raw_data(cfg)
n_train = split_index(cfg, X.shape[0])
x_star, scale = state_scaling(cfg, X[:n_train, :-1])
Xn = normalize(X[:, :-1], x_star, scale)                    # x_0..x_{N-1}, shape (M, N, n_x)
Yn = Xn[:, :, cfg.OUTPUT_STATES]                            # y_k = normalized measured states
ANCHOR = getattr(cfg, 'EQUILIBRIUM_ANCHOR', False)
if ANCHOR:
    # Inputs as normalized deviations from the nominal input U_STAR, whose equilibrium is X_STAR,
    # so that the equilibrium corresponds to z = 0 and T_dagger(0) = 0
    u_star, u_scale = input_scaling(cfg, U[:n_train])
    U = normalize(U, u_star, u_scale)

as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)
x_train, y_train, u_train = as_tensor(Xn[:n_train]), as_tensor(Yn[:n_train]), as_tensor(U[:n_train])
x_test, y_test, u_test = as_tensor(Xn[n_train:]), as_tensor(Yn[n_train:]), as_tensor(U[n_train:])

os.makedirs('NLOX_Model', exist_ok=True)
np.savetxt(os.path.join('NLOX_Model', 'scaling.csv'), np.column_stack((x_star, scale)), delimiter=',',
           header='x_star,scale (one row per state)')
if ANCHOR:
    np.savetxt(os.path.join('NLOX_Model', 'input_scaling.csv'), np.column_stack((u_star, u_scale)), delimiter=',',
               header='u_star,scale (one row per input)')

#############################################################################################################################################################################################
#Observer and networks
n_y = len(cfg.OUTPUT_STATES)
B = np.ones((len(cfg.A_DIAG), n_y)) if cfg.B_OBS is None else np.asarray(cfg.B_OBS, dtype=float)
model = NLOX(cfg.A_DIAG, B, n_x=cfg.N_STATES, n_u=cfg.N_INPUTS, dt=cfg.DT, neurons=cfg.NEURONS,
             hidden_layers=cfg.HIDDEN_LAYERS, separate_mapping=cfg.SEPARATE_MAPPING, anchor=ANCHOR)
train_cfg = cfg.TRAINING[cfg.TRAINING_MODE]
EPOCHS, BATCH_SIZE = train_cfg['EPOCHS'], train_cfg['BATCH_SIZE']
optimizer = getattr(torch.optim, train_cfg['OPTIMIZER'])(model.parameters(), lr=train_cfg['LR'])
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS) if train_cfg['COSINE_DECAY'] else None
print(f"{n_train} training and {X.shape[0] - n_train} test trajectories, observer dimension {model.n_z}, "
      f"{sum(p.numel() for p in model.parameters())} trainable parameters")
print(f"Training mode '{cfg.TRAINING_MODE}': {train_cfg['OPTIMIZER']}, batch size {BATCH_SIZE}, "
      f"learning rate {train_cfg['LR']:g}, {EPOCHS} epochs, equilibrium anchor {'on' if ANCHOR else 'off'}")


def test_loss():
    with torch.no_grad():
        return observer_loss(model(y_test, u_test), x_test).item()


#############################################################################################################################################################################################
#Training (Algorithm 1): one optimization step per batch of training trajectories
train_history, test_history = [], []
n_batches = max(1, n_train // BATCH_SIZE)
t_start = time.time()
for epoch in range(EPOCHS):
    epoch_loss = 0.0
    for idx in np.array_split(rng.permutation(n_train), n_batches):
        optimizer.zero_grad()
        loss = observer_loss(model(y_train[idx], u_train[idx]), x_train[idx])
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(idx)
    if scheduler is not None:
        scheduler.step()
    train_history.append(epoch_loss / n_train)
    test_history.append(test_loss())
    if epoch % max(1, EPOCHS // 20) == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch + 1}/{EPOCHS}: training loss = {train_history[-1]:.4e}, "
              f"test loss = {test_history[-1]:.4e}, elapsed {time.time() - t_start:.0f} s", flush=True)

torch.save(model.state_dict(), os.path.join('NLOX_Model', 'nlox.pt'))

#############################################################################################################################################################################################
#Test trajectories
with torch.no_grad():
    xhat_test = model(y_test, u_test).numpy()
x_true = x_test.numpy()

os.makedirs('NLOX_Results', exist_ok=True)
for s in range(cfg.N_STATES):
    np.savetxt(os.path.join('NLOX_Results', f'xhat_x{s + 1}.csv'), xhat_test[:, :, s].T, delimiter=',')
    np.savetxt(os.path.join('NLOX_Results', f'x_x{s + 1}.csv'), x_true[:, :, s].T, delimiter=',')

cut = cfg.TRANSIENT_CUTOFF
rmse = rmse_per_state(xhat_test[:, cut:], x_true[:, cut:])
print("NLOX test RMSE over all test trajectories (%s): %s"
      % (f"after the first {cut} steps" if cut > 0 else "whole trajectories", ", ".join(f"x{s + 1} {r:.4e}" for s, r in enumerate(rmse))))

plt.figure(figsize=(8, 5))
plt.semilogy(np.arange(1, EPOCHS + 1), train_history, label='Training')
plt.semilogy(np.arange(1, EPOCHS + 1), test_history, label='Test')
plt.xlabel('Epoch')
plt.ylabel('Loss (Eq. 8)')
plt.legend()
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join('NLOX_Results', 'training_loss.png'))
plt.close()
