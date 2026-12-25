"""Settings for the 2D benchmark. Paths are relative to this file."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "generated" / "rae"
CONCEPTS = ("0", "45", "90", "135")
PHASES = ("oil", "water")
PREFIX = {"oil": "OILRATSC", "water": "WATRATSC"}
CHANNELS = [f"{v}_P{i}" for v in PREFIX.values() for i in range(1, 6)]
DAYS = np.array([1, 5, 15, 30, *range(150, 7651, 150)])
STEPS = np.arange(3, 30)
N = 1000
TRAIN_SIZE, VALIDATION_SIZE = 800, 100

# Training defaults for Spyder. Command-line flags override these three values.
ACTION = "check"  # check, smoke, train
MODE = "both"     # separate, pooled, both
RUN = "v01"

SEED = 42
BATCH = 100
EPOCHS = 5000
PATIENCE = 600
HIDDEN = 100
LATENT = 64
LR = 1e-4
LR_PATIENCE = 250
LR_FACTOR = 0.5
GRAD_CLIP = 1.0
PLOT_DPI = 350
