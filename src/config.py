"""
Shared configuration for the Insider Threat XAI project.
Centralizes paths, random seeds, and key hyperparameters so every
module (data gen, features, model, training, explainability) agrees.
"""
import os

# ---------------------------------------------------------------- paths ----
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_LOG_DIR = os.path.join(DATA_DIR, "raw_logs")          # CERT-style csvs
FEATURES_DIR = os.path.join(DATA_DIR, "features")          # engineered features
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")

for d in [RAW_LOG_DIR, FEATURES_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ------------------------------------------------------------ simulation ---
RANDOM_SEED = 42

N_USERS = 10                   # total employees simulated (SMOKE TEST - small)
N_DAYS = 5                      # simulation horizon (business days incl weekends) (SMOKE TEST - small)
START_DATE = "2023-01-01"

# Insider threat scenarios modeled after the real CERT scenario catalogue
# (Glasser & Lindauer, 2013 - "Bridging the Gap: A Pragmatic Approach to
# Generating Insider Threat Data"):
#   Scenario 1: Data exfiltration via USB before leaving the company
#   Scenario 2: Disgruntled employee - after-hours logic-bomb / sabotage behavior
#   Scenario 3: IP theft via email to a competitor / personal webmail
N_MALICIOUS_USERS_PER_SCENARIO = 8      # ~24 malicious actors / 400 = 6% (realistic rarity)
MALICIOUS_WINDOW_DAYS = (7, 21)         # scenario activity burst length range

# ----------------------------------------------------------- feature eng ---
SEQUENCE_LENGTH = 14            # days of history fed to the LSTM per sample
ROLLING_WINDOW = 7              # rolling mean/std window for behavioral drift

# ---------------------------------------------------------------- model ----
BATCH_SIZE = 64
HIDDEN_DIM = 64
NUM_LSTM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EPOCHS = 1
EARLY_STOP_PATIENCE = 6

TRAIN_FRAC = 0.7
VAL_FRAC = 0.15
# remaining fraction -> test
