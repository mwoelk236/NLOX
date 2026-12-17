"""Settings for the Williams-Otto reactor case study (Section 5.2 of the paper)."""

SEED = 0                 # Random seed for the simulation and training

# Simulation (Eq. 26); time is scaled by the residence time tau* = W / (F_A + F_B_MEAN)
DT = 0.1                 # Sampling time t_s [tau*]
TRIAL_LENGTH = 1000      # Time steps per trajectory N (100 tau*)
N_TRAJ = 200             # Number of trajectories M
F_A = 3.5                # Feed flow rate of A [kg/s]
W = 2500.0               # Reactor holdup [kg]
F_B_MEAN, F_B_STD = 6.0, 1.0      # Feed flow rate of B, F_B ~ N(6.0, 1.0) [kg/s]
T_R_MEAN, T_R_STD = 100.0, 15.0   # Reactor temperature, T_R ~ N(100, 15) [deg C]
U_HOLD = 5.0             # New input values are drawn every U_HOLD residence times
XA0_RANGE = (0.2, 0.6)   # x_A(0) ~ U[0.2, 0.6], x_B(0) = 1 - x_A(0), other mass fractions zero
K0 = (1.6599e6, 7.2117e8, 2.6745e12)   # Pre-exponential factors of k1, k2, k3 [1/s]
EA = (6666.67, 8333.33, 11111.0)       # Activation temperatures of k1, k2, k3 [K]
DISTURBANCE = False      # True sets F_B = F_B_MEAN + d2 at every sampling time (Section 5.2.3)
D_STD = 1.2              # Standard deviation of d2 [kg/s]

# Data
N_STATES = 6             # Mass fractions x_A, x_B, x_C, x_E, x_G, x_P
N_INPUTS = 2             # u = [F_B, T_R]
OUTPUT_STATES = [3, 5]   # Measured outputs y = [x_E, x_P]
X_STAR = (0.132, 0.236, 0.0178, 0.320, 0.2032, 0.092)   # Equilibrium point at u = U_STAR (deviation variables)
U_STAR = (6.0, 100.0)    # Nominal inputs F_B [kg/s] and T_R [deg C]
TRAIN_FRACTION = 0.7     # 140 training, 60 test trajectories
STATE_LABELS = ['x_A', 'x_B', 'x_C', 'x_E', 'x_G', 'x_P']
TIME_LABEL = r'$t/\tau^*$'

# Observer (Eq. 6)
A_DIAG = [-float(i) for i in range(1, 15)]   # A = diag(-1, -2, ..., -14), n_z = 14
B_OBS = None             # B = ones(14, 2) when None

# Networks and training (Algorithm 1)
NEURONS = 32 if DISTURBANCE else 64   # Neurons per hidden layer of omega and every T_dagger network
HIDDEN_LAYERS = 3        # Hidden layers (D = 4 layers in total)
SEPARATE_MAPPING = True  # One T_dagger network per state (six networks)
EQUILIBRIUM_ANCHOR = True  # Deviation inputs u - U_STAR (normalized) and T_dagger(0) = 0; False is the form of the paper
TRAINING_MODE = 'fast'   # 'fast' (default) or 'paper'
TRAINING = {
    # Mini-batches of trajectories and Adam with a cosine-decaying learning rate
    'fast':  dict(OPTIMIZER='Adam', BATCH_SIZE=14, LR=1e-3, EPOCHS=150, COSINE_DECAY=True),
    # Procedure of the paper (Algorithm 1): RMSprop, one trajectory per update, eta = 1e-6, E = 300 epochs
    'paper': dict(OPTIMIZER='RMSprop', BATCH_SIZE=1, LR=1e-6, EPOCHS=300, COSINE_DECAY=False),
}

# Model-based observers (Sections 5.2.1-5.2.2)
EKF_Q = 0.01             # Q = EKF_Q I_6
EKF_R = 1e-4             # R = EKF_R I_2
EKF_P0 = 1.0             # P(0) = EKF_P0 I_6
SMO_L = [[0.2, 0.0], [0.5, 0.5], [0.8, 0.8], [0.2, 0.0], [0.0, 0.4], [0.0, 0.2]]   # Gain L' (6 x 2)
SMO_EPS = 0.05           # Boundary layer epsilon in tanh(e / epsilon)

# Comparison
COMPARISON_TRIAL = 0     # Test trajectory used for the state estimate plot
TRANSIENT_CUTOFF = 0     # Initial steps (observer start-up) left out of the RMSE; 0 uses the whole trajectory
