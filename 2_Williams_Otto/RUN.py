"""Run the full NLOX pipeline for the Williams-Otto reactor case study.

The simulator is run first, then the NLOX training in ../NLOX/, the model-based observers (EKF, SMO)
and the comparison. All outputs are written to this folder. The pipeline stops if any step fails.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, os.pardir, 'NLOX')

steps = [
    os.path.join(HERE, 'Example_williams_otto_sim.py'),  # simulate trajectories             -> State_Data/
    os.path.join(CORE, 'train_NLOX.py'),                 # train and test NLOX (Algorithm 1)  -> NLOX_Model/, NLOX_Results/
    os.path.join(HERE, 'EKF.py'),                        # extended Kalman filter             -> Baseline_Results/
    os.path.join(HERE, 'SMO.py'),                        # adaptive sliding mode observer     -> Baseline_Results/
    os.path.join(CORE, 'Method_Comparison.py'),          # RMSE table and state estimate plot -> Result_Plot/
]

for step in steps:
    print(f"Running {os.path.basename(step)}...", flush=True)
    subprocess.run([sys.executable, step], check=True, cwd=HERE)
    print(f"Finished running {os.path.basename(step)}\n", flush=True)
