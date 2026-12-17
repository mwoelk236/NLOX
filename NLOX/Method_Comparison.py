"""Compare NLOX with the model-based observer(s) on the comparison test trajectory.

Run from a case-study folder after train_NLOX.py and the model-based observer script(s).

Every method is evaluated on test trajectory COMPARISON_TRIAL in normalized deviation variables.
The first TRANSIENT_CUTOFF steps (observer start-up) can be left out (default 0, the whole trajectory). For every state the RMSE is
reported, together with the root of the sum of the squared RMSEs (RSSE) over all states.

Input
    NLOX_Results/xhat_x*.csv, x_x*.csv       NLOX estimates and true states on the test trajectories
    Baseline_Results/<method>_x*.csv         estimates of the model-based observers (all found are used)
Output
    Result_Plot/test_rmse.txt               RMSE per state and RSSE of every method
    Result_Plot/state_estimates.png         estimates of every state over time (Figs. 3 and 6 of the paper)
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

from nlox_core import load_config

plt.rcParams['figure.dpi'] = 300
cfg = load_config()
n = cfg.N_STATES
trial = cfg.COMPARISON_TRIAL
cut = cfg.TRANSIENT_CUTOFF
labels = getattr(cfg, 'STATE_LABELS', [f'x_{s + 1}' for s in range(n)])
time_label = getattr(cfg, 'TIME_LABEL', r'$t$')

load = lambda f: np.loadtxt(f, delimiter=',', ndmin=2)
x_true = np.column_stack([load(os.path.join('NLOX_Results', f'x_x{s + 1}.csv'))[:, trial] for s in range(n)])
estimates = {}

#Model-based observers, in a fixed order when present
names = {'KKL_analytical': 'Bernard and Andrieu', 'EKF': 'EKF', 'SMO': 'SMO'}
found = sorted({os.path.basename(f).rsplit('_x', 1)[0] for f in glob.glob(os.path.join('Baseline_Results', '*_x1.csv'))},
               key=lambda m: list(names).index(m) if m in names else len(names))
for method in found:
    estimates[names.get(method, method)] = np.column_stack(
        [load(os.path.join('Baseline_Results', f'{method}_x{s + 1}.csv'))[:, 0] for s in range(n)])

estimates['NLOX'] = np.column_stack([load(os.path.join('NLOX_Results', f'xhat_x{s + 1}.csv'))[:, trial] for s in range(n)])

#RMSE per state and RSSE
span = f"first {cut} steps left out" if cut > 0 else "whole trajectory"
lines = [f"Test RMSE on test trajectory {trial} (normalized deviation variables, {span})",
         f"{'Method':<22}" + "".join(f"{lab:>12}" for lab in labels) + f"{'RSSE':>12}"]
for name, xhat in estimates.items():
    rmse = np.sqrt(np.mean((xhat[cut:] - x_true[cut:]) ** 2, axis=0))
    lines.append(f"{name:<22}" + "".join(f"{r:>12.4e}" for r in rmse) + f"{np.sqrt(np.sum(rmse ** 2)):>12.4e}")
summary = "\n".join(lines) + "\n"
print(summary, end='')

os.makedirs('Result_Plot', exist_ok=True)
with open(os.path.join('Result_Plot', 'test_rmse.txt'), 'w') as f:
    f.write(summary)

#State estimates over time
colors = {'Bernard and Andrieu': '#78dbe1', 'EKF': '#ffb600', 'SMO': 'green', 'NLOX': 'red'}
t = np.arange(x_true.shape[0]) * cfg.DT
rows = int(np.ceil(n / 2)) if n > 2 else n
cols = 2 if n > 2 else 1
fig, axes = plt.subplots(rows, cols, figsize=(12 if cols == 2 else 10, 2.8 * rows + 0.8), sharex=True, squeeze=False)
for s, ax in enumerate(axes.T.ravel()[:n]):
    ax.plot(t, x_true[:, s], 'k-', linewidth=2.5, label='True state')
    for name, xhat in estimates.items():
        ax.plot(t, xhat[:, s], color=colors.get(name), linewidth=1.2, label=name)
    ax.set_ylabel(rf'$\tilde{{{labels[s]}}}$')
    ax.set_xlim(0, t[-1])
for ax in axes[-1]:
    ax.set_xlabel(time_label)
handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc='upper center', ncol=len(legend_labels), frameon=False)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(os.path.join('Result_Plot', 'state_estimates.png'))
plt.close()
