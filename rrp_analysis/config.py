import os

# Directories
RAW_STEPS_DIR = "rrp_raw_steps"
OUTPUT_DIR = "output"
CSV_DIR = os.path.join(OUTPUT_DIR, "csv")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

# Final snapshot reference for static end-state diagnostics
FINAL_STEP = 25000
FINAL_PKL_PATH = os.path.join(RAW_STEPS_DIR, f"rrp_step_{FINAL_STEP:05d}.pkl")

# Sampling intervals
SNAPSHOT_INTERVAL_FAST = 100
SNAPSHOT_INTERVAL_FULL = 40

# Myrheim-Meyer dimension estimation parameters
MM_INTERVAL_FAST = 200
MM_INTERVAL_FULL = 500

# Simulation / network parameters
RANDOM_SEED = 42
MIN_WEIGHT = 0.0999  # Matches w_min in RelationalReactionNetwork_Version1
