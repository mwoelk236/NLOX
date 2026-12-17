"""Settings for the bioreactor case study (Section 5.1 of the paper)."""

SEED = 0                 # Random seed for the simulation, training and baseline initialization

# Simulation (Eq. 19)
DT = 0.1                 # Sampling time t_s [s]
TRIAL_LENGTH = 1000      # Time steps per trajectory N (100 s)
N_TRAJ = 300             # Number of trajectories M
X1_RANGE = (0.05, 0.10)  # Initial microorganism concentration x1(0) ~ U[0.05, 0.10]
X2_RANGE = (0.05, 0.10)  # Initial substrate concentration x2(0) ~ U[0.05, 0.10]
U_MEAN = 0.4             # Mean of the log-normal input u
U_STD = 0.2              # Standard deviation of the log-normal input u
A1, A2, A3, A4 = 1.0, 1.0, 1.0, 0.1   # Contois growth rate mu = A1 x2 / (A2 x1 + x2); feed substrate A4
DISTURBANCE = False      # True adds the disturbance d1 to the input (Eq. 25, Section 5.1.4)
D_STD = 0.01             # Standard deviation of the increments of d1
U_HOLD = 10.0 if DISTURBANCE else 5.0   # A new input value is drawn every U_HOLD seconds

# Data
N_STATES = 2             # x1 (microorganism), x2 (substrate)
N_INPUTS = 1             # u (dilution rate)
OUTPUT_STATES = [0]      # Measured output y = x1
X_STAR = (0.06, 0.04)    # Reference point of the deviation variables (equilibrium at u = U_STAR)
U_STAR = (0.4,)          # Nominal input (mean of u)
TRAIN_FRACTION = 0.7     # 210 training, 90 test trajectories

# Observer (Eq. 6)
A_DIAG = [-3.0, -6.0]    # A = diag(-3, -6)
B_OBS = None             # B = ones(n_z, n_y) when None

# Networks and training (Algorithm 1)
NEURONS = 48             # Neurons per hidden layer of omega and T_dagger
HIDDEN_LAYERS = 3        # Hidden layers (D = 4 layers in total)
SEPARATE_MAPPING = False # One T_dagger network per state
EQUILIBRIUM_ANCHOR = True  # Deviation inputs u - U_STAR (normalized) and T_dagger(0) = 0; False is the form of the paper
TRAINING_MODE = 'fast'   # 'fast' (default) or 'paper'
TRAINING = {
    # Mini-batches of trajectories and Adam with a cosine-decaying learning rate
    'fast':  dict(OPTIMIZER='Adam', BATCH_SIZE=15, LR=1e-3, EPOCHS=120, COSINE_DECAY=True),
    # Procedure of the paper (Algorithm 1): RMSprop, one trajectory per update, eta = 1e-5, E = 200 epochs
    'paper': dict(OPTIMIZER='RMSprop', BATCH_SIZE=1, LR=1e-5, EPOCHS=200, COSINE_DECAY=False),
}

# Analytical KKL observer of Bernard and Andrieu (Section 5.1.1)
KKL_LAMBDAS = (3.0, 6.0) # lambda*_1, lambda*_2 (kappa = 3, lambda = 1, 2)

# Comparison
COMPARISON_TRIAL = 0     # Test trajectory used for the comparison plot and table
TRANSIENT_CUTOFF = 0     # Initial steps (observer start-up) left out of the RMSE; 0 uses the whole trajectory
