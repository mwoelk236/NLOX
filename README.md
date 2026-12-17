# NLOX — Neural Luenberger State Observer for Nonautonomous Nonlinear Systems

[![Paper](https://img.shields.io/badge/J.%20Process%20Control-10.1016%2Fj.jprocont.2026.103731-blue)](https://doi.org/10.1016/j.jprocont.2026.103731)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)

Python code for the **neural Luenberger observer for nonlinear systems with external inputs (NLOX)**, a model-free state observer for input-affine nonlinear systems. NLOX follows the Kazantzis–Kravaris/Luenberger (KKL) observer structure with an input-affine correction term, and learns both that term and the inverse of the injective state transformation with neural networks from a dataset of inputs, outputs and states.

This repository accompanies

> M. Woelk, J. Morris and W. Tang, "Neural Luenberger state observer for nonautonomous nonlinear systems," *Journal of Process Control*, vol. 163, 103731, 2026. [doi:10.1016/j.jprocont.2026.103731](https://doi.org/10.1016/j.jprocont.2026.103731)

---

## Method overview

For an input-affine system

```math
\dot{x} = f(x) + g(x)\,u, \qquad y = h(x),
```

with unknown $f$, $g$ and $h$, a KKL observer for nonautonomous systems (Bernard and Andrieu, 2018) uses linear observer dynamics with an input-affine term and a static left inverse,

```math
\dot{z} = A z + B y + \omega(z)\,u, \qquad \hat{x} = T^\dagger(z),
```

where $A$ is Hurwitz, $(A, B)$ is controllable, and $T^\dagger$ is a left inverse of an injective map $T$ from the states to the observer states. Instead of solving the model-based PDE for $T$, NLOX learns $\omega(z \mid \theta)$ and $T^\dagger(z \mid \vartheta)$ as fully connected tanh networks.

With sampling time $t_s$, the observer is discretized by forward Euler,

```math
z_{k+1} = z_k + t_s \left( A z_k + B y_k + \omega(z_k \mid \theta)\, u_k \right), \qquad z_0 = 0,
```

and both networks are trained together on $M$ trajectories of length $N$ by minimizing the observation error

```math
\hat{\mathcal{R}}(\theta, \vartheta) = \frac{1}{MN} \sum_{i=1}^{M} \sum_{k=0}^{N-1} \left\| x_k^{(i)} - T^\dagger\!\left(z_k^{(i)} \mid \vartheta\right) \right\|_2^2 ,
```

with gradients obtained by backpropagation through the whole observer rollout. The true states are needed only for this offline training. Online, the observer runs on input–output data alone.

---

## Repository structure

```
NLOX/
├── README.md
├── requirements.txt
├── NLOX/                          shared implementation of the method
│   ├── nlox_core.py               networks, observer rollout, loss, data scaling
│   ├── train_NLOX.py              training (Algorithm 1) and evaluation on the test trajectories
│   └── Method_Comparison.py       RMSE table and state-estimate plot of NLOX and the model-based observers
├── 1_Bioreactor/                  bioreactor case study (Section 5.1)
│   ├── config.py                  all settings of this case study
│   ├── Example_bioreactor_sim.py  simulator
│   ├── bioreactor_model.py        model used by the simulator and the analytical observer
│   ├── baseline_common.py         common test trajectory and initial estimate of the analytical observer
│   ├── KKL_analytical.py          analytical KKL observer of Bernard and Andrieu
│   └── RUN.py                     runs the full pipeline for this case
└── 2_Williams_Otto/               Williams-Otto reactor case study (Section 5.2)
    ├── config.py                  all settings of this case study
    ├── Example_williams_otto_sim.py  simulator
    ├── williams_otto_model.py     model and Jacobian used by the simulator and the model-based observers
    ├── baseline_common.py         common test trajectory and initial estimate of the model-based observers
    ├── EKF.py                     extended Kalman filter
    ├── SMO.py                     adaptive sliding mode observer
    └── RUN.py                     runs the full pipeline for this case
```

The scripts in `NLOX/` hold no case-specific numbers. They read `config.py` from the folder they are run in and write their outputs there. The analytical observer needs the system equations and therefore lives in the case folder.

### Data flow within a case folder

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `Example_*_sim.py` | `config.py` | `State_Data/` (states and inputs in physical units) |
| 2 | `../NLOX/train_NLOX.py` | `State_Data/` | `NLOX_Model/` (network parameters, scaling), `NLOX_Results/` (test estimates, loss history) |
| 3 | `KKL_analytical.py` (bioreactor), `EKF.py` and `SMO.py` (Williams–Otto) | `State_Data/` | `Baseline_Results/` |
| 4 | `../NLOX/Method_Comparison.py` | `NLOX_Results/`, `Baseline_Results/` | `Result_Plot/` |

---

## Installation

```bash
git clone https://github.com/mwoelk236/NLOX.git
cd NLOX
pip install -r requirements.txt
```

Requires Python 3.9 or newer with NumPy, SciPy, Matplotlib and PyTorch. Training runs on a single CPU core.

## Usage

Run a case study from its folder

```bash
cd 1_Bioreactor        # or 2_Williams_Otto
python RUN.py
```

Single steps can be rerun from the same folder, for example `python ../NLOX/train_NLOX.py` after changing a network setting in `config.py`. Both case studies have a `DISTURBANCE` switch in `config.py` for the disturbance cases of the paper (Sections 5.1.4 and 5.2.3). After changing it, run `RUN.py` again so that the data are simulated anew.

### Training modes

`TRAINING_MODE` in `config.py` selects how the loss is minimized. Both modes use the same observer, networks, data and loss.

| Mode | Optimizer | Trajectories per update | Learning rate | Epochs |
|---|---|---|---|---|
| `'paper'` | RMSprop | 1 | $10^{-5}$ (bioreactor), $10^{-6}$ (Williams–Otto) | 200 (bioreactor), 300 (Williams–Otto) |
| `'fast'` (default) | Adam | 15 (bioreactor), 14 (Williams–Otto) | $10^{-3}$, cosine decay | 120 (bioreactor), 150 (Williams–Otto) |

The paper mode is the training procedure of Algorithm 1 in the paper and takes several hours per case study on a single CPU core. The fast mode takes about 10 minutes per case study. The fast mode was developed after publication to reduce the training time. It minimizes the same loss for the same observer and networks, using mini-batches of trajectories and Adam, which reaches a similar accuracy in a fraction of the training time and without a computing cluster.

### Equilibrium anchor

`EQUILIBRIUM_ANCHOR` in `config.py` (default `True`) gives the observer a fixed equilibrium in the observer space. The inputs enter the observer as normalized deviations from the nominal input $u^{\ast}$ (`U_STAR`), and the inverse map is written as

```math
T^\dagger(z) = N(z \mid \vartheta) - N(0 \mid \vartheta),
```

with $N$ the network, so that $T^\dagger(0) = 0$ holds exactly. This is consistent with the KKL observer. With $\tilde{u} = u - u^{\ast}$, the system $\dot{x} = \big(f(x) + g(x)\,u^{\ast}\big) + g(x)\,\tilde{u}$ is again input-affine. If $x^{\ast}$ (`X_STAR`) is the equilibrium under $u^{\ast}$ and $x$ and $y$ are deviation variables around it, the PDE for $T$ evaluated at $x^{\ast}$ gives $A\,T(x^{\ast}) = 0$, and therefore $T(x^{\ast}) = 0$. The observer state $z_0 = 0$ then corresponds to the initial estimate $\hat{x}_0 = x^{\ast}$.

Together with the fast training mode, the equilibrium anchor and the input scaling were developed after publication. Both reduce the estimation error once the observer has started up. Setting `EQUILIBRIUM_ANCHOR = False` recovers the form of the paper, with the inputs in physical units and an unconstrained $T^\dagger$.

All scripts fix a random seed (`SEED = 0` in `config.py`) so that runs are repeatable. Exact numbers depend on the random seed and on the NumPy, SciPy and PyTorch versions.

---

## Case study: Bioreactor

A constant-volume bioreactor with Contois growth kinetics (Gauthier et al., 1992),

```math
\dot{x}_1 = \mu(x_1, x_2)\, x_1 - u\, x_1, \qquad
\dot{x}_2 = -\mu(x_1, x_2)\, x_1 + u\,(0.1 - x_2), \qquad
y = x_1, \qquad
\mu(x_1, x_2) = \frac{x_2}{x_1 + x_2},
```

where $x_1$ and $x_2$ are the microorganism and substrate concentrations and the dilution rate $u > 0$ is the input. Three hundred trajectories with initial conditions in $[0.05, 0.1] \times [0.05, 0.1]$ are simulated for 100 s with a sampling time of 0.1 s. The input is drawn from a log-normal distribution with mean 0.4 and standard deviation 0.2 and held for 5 s. The trajectories are split 70:30 into training and test sets, and the states are shifted to deviation variables and normalized to $[-1, 1]$ with the range of the training data.

| Parameter | Symbol | Value |
|---|---|---|
| Trajectories (training / test) | $M$ | 300 (210 / 90) |
| Time steps per trajectory | $N$ | 1000 |
| Observer matrices | $A$, $B$ | $\mathrm{diag}(-3, -6)$, $[1, 1]^\top$ |
| Observer dimension | $d_z$ | 2 |
| Hidden layers of $\omega$ and $T^\dagger$ | $D - 1$ | 3 |
| Neurons per hidden layer | $d_{\ell}$ | 48 |
| Activation | $\sigma$ | $\tanh$ |

The network size and number of trajectories were selected by a grid search over 16, 32 and 48 neurons per layer and 100, 200 and 300 trajectories (Table 1 of the paper). These settings can be changed in `config.py`.

### Analytical KKL observer

NLOX is compared with the model-based KKL observer of Bernard and Andrieu (`KKL_analytical.py`), which uses the closed-form transformation $T$ for this system with $\lambda^{\ast}_1 = 3$ and $\lambda^{\ast}_2 = 6$, written in the original coordinates. It runs on the same test trajectory as NLOX, receives the sampled output and input held over each sampling interval, and starts from an initial estimate drawn from the initial-condition distribution.

### Disturbance

With `DISTURBANCE = True`, a disturbance $d_1$ enters the input (Eq. 25 of the paper),

```math
\dot{x}_1 = \mu(x_1, x_2)\, x_1 - (u + d_1)\, x_1, \qquad
\dot{x}_2 = -\mu(x_1, x_2)\, x_1 + (u + d_1)(0.1 - x_2).
```

At every sampling time an increment drawn from $\mathcal{N}(0, 0.01^2)$ is added to $d_1$, and $d_1$ restarts whenever a new input value is drawn. In this case the input is held for 10 s, and $u + d_1$ is kept nonnegative. The applied input $u + d_1$ is recorded, so both observers receive the perturbed input. The networks keep 3 hidden layers with 48 neurons each.

---

## Case study: Williams–Otto reactor

A nonisothermal CSTR with the reactions $A + B \rightarrow C$, $B + C \rightarrow P + E$ and $C + P \rightarrow G$ (de Carvalho and Alvarez, 2020). The mass balances of the six components are

```math
\begin{aligned}
\dot{x}_A &= \tfrac{F_A - (F_A + F_B)\, x_A}{W} - k_1 x_A x_B, &
\dot{x}_B &= \tfrac{F_B - (F_A + F_B)\, x_B}{W} - k_1 x_A x_B - k_2 x_B x_C, \\
\dot{x}_C &= -\tfrac{(F_A + F_B)\, x_C}{W} + 2 k_1 x_A x_B - 2 k_2 x_B x_C - k_3 x_C x_P, &
\dot{x}_E &= -\tfrac{(F_A + F_B)\, x_E}{W} + 2 k_2 x_B x_C, \\
\dot{x}_G &= -\tfrac{(F_A + F_B)\, x_G}{W} + \tfrac{3}{2} k_3 x_C x_P, &
\dot{x}_P &= -\tfrac{(F_A + F_B)\, x_P}{W} + k_2 x_B x_C - \tfrac{1}{2} k_3 x_C x_P,
\end{aligned}
```

with Arrhenius rate constants

```math
k_1 = 1.6599 \times 10^{6}\, e^{-6666.67 / (T_R + 273.15)}, \quad
k_2 = 7.2117 \times 10^{8}\, e^{-8333.33 / (T_R + 273.15)}, \quad
k_3 = 2.6745 \times 10^{12}\, e^{-11111 / (T_R + 273.15)} .
```

The inputs are $u = [F_B, T_R]$ and the measured outputs are $y = [x_E, x_P]$. Time is scaled by the residence time $\tau^{\ast} = W / (F_A + F_B)$ with the mean of $F_B$, and the states are shifted to deviation variables around the equilibrium point. Two hundred trajectories are simulated for $100\,\tau^{\ast}$ with a sampling time of $0.1\,\tau^{\ast}$, and the inputs are redrawn every $5\,\tau^{\ast}$.

| Parameter | Value |
|---|---|
| $F_A$ | 3.5 kg/s |
| $F_B$ | $\mathcal{N}(6.0, 1.0^2)$ kg/s |
| $T_R$ | $\mathcal{N}(100, 15^2)$ °C |
| $W$ | 2500 kg |
| $x_A(0)$ | $\mathcal{U}[0.2, 0.6]$ |
| $x_B(0)$ | $1 - x_A(0)$ |
| $x_C(0), x_E(0), x_G(0), x_P(0)$ | 0 |

The observer matrices are $A = \mathrm{diag}(-1, -2, \ldots, -14)$ and $B = \mathbf{1}_{14 \times 2}$, so the observer dimension is $d_z = 14$. The network $\omega$ has 3 hidden layers with 64 neurons and 28 outputs. The inverse map $T^\dagger$ consists of six networks of the same size, one per state, which are trained together with $\omega$ on the sum of their losses. This gives 11,100 parameters for $\omega$ and 56,070 for the six networks of $T^\dagger$. The network size and number of trajectories were selected by a grid search over 16, 32, 48 and 64 neurons per layer and 50, 100 and 200 trajectories (Table 5 of the paper).

| Parameter | Symbol | Value |
|---|---|---|
| Trajectories (training / test) | $M$ | 200 (140 / 60) |
| Time steps per trajectory | $N$ | 1000 |
| Observer dimension | $d_z$ | 14 |
| Hidden layers of $\omega$ and $T^\dagger$ | $D - 1$ | 3 |
| Neurons per hidden layer | $d_{\ell}$ | 64 (32 with disturbance) |
| Networks in $T^\dagger$ | | 6 |

An analytical KKL observer is not available for this system. NLOX is compared with two observers that use the model, run on the same test trajectory and started from an initial estimate drawn independently from the initial-condition distribution.

- **EKF** (`EKF.py`), the continuous-time extended Kalman filter with $Q = 0.01\, I_6$, $R = 10^{-4}\, I_2$ and $P(0) = I_6$.
- **SMO** (`SMO.py`), the adaptive sliding mode observer with $\rho(t) = [\,|x_E - \hat{x}_E|, |x_P - \hat{x}_P|\,]$, $\epsilon = 0.05$ and the gain

```math
L' = \begin{bmatrix} 0.2 & 0.5 & 0.8 & 0.2 & 0 & 0 \\ 0 & 0.5 & 0.8 & 0 & 0.4 & 0.2 \end{bmatrix}^\top .
```

### Disturbance

With `DISTURBANCE = True`, the feed flow rate of B becomes $F_B = 6.0 + d_2$ with $d_2 \sim \mathcal{N}(0, 1.2^2)$ drawn at every sampling time, while $T_R$ is redrawn every $5\,\tau^{\ast}$ as before (Section 5.2.3 of the paper). The applied $F_B$ is recorded and given to all observers. Following the grid search of the paper, the networks use 32 neurons per hidden layer in this case.

## Outputs

`train_NLOX.py` prints the test RMSE of NLOX over all test trajectories and saves the training history. `Method_Comparison.py` prints the RMSE of every observer for each state on the comparison test trajectory, together with the RSSE (root of the sum of the squared RMSEs), writes them to `Result_Plot/test_rmse.txt`, and plots the state estimates over time (`Result_Plot/state_estimates.png`). The RMSE is computed over the whole trajectory, including the start-up of the observers. `TRANSIENT_CUTOFF` in `config.py` can leave out a number of initial steps.

## Implementation notes

- The analytical KKL observer evaluates the transformation $T$ by Gauss–Legendre quadrature and its Jacobian by central differences, so the observer is integrated in the original coordinates.
- The observer states are initialized at $z_0 = 0$ for every trajectory, during training and testing.
- With `EQUILIBRIUM_ANCHOR = True`, the input scaling (nominal input and largest absolute deviation in the training data) is saved to `NLOX_Model/input_scaling.csv`. With `EQUILIBRIUM_ANCHOR = False`, the inputs enter the observer in physical units (dilution rate for the bioreactor, $F_B$ in kg/s and $T_R$ in °C for the Williams–Otto reactor).

---

## Citation

If you use this code, please cite

```bibtex
@article{woelk2026nlox,
  title   = {Neural {L}uenberger state observer for nonautonomous nonlinear systems},
  author  = {Woelk, Moritz and Morris, Jarod and Tang, Wentao},
  journal = {Journal of Process Control},
  volume  = {163},
  pages   = {103731},
  year    = {2026},
  doi     = {10.1016/j.jprocont.2026.103731}
}
```

## Acknowledgments

This work was supported by the American Chemical Society Petroleum Research Fund (Award #66911-DNI9) and by the National Science Foundation, Division of Chemical, Bioengineering, Environmental and Transport Systems (Award #2414369). Computing resources were provided by the North Carolina State University High Performance Computing Services Core Facility (RRID:SCR_022168).

## Contact

Moritz Woelk, Department of Chemical and Biomolecular Engineering, North Carolina State University.
For questions about the code, please open an issue in this repository.
