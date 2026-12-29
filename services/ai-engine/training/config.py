"""Konfiguracja treningu CNN. Klasy pochodzą z src/classes.json (jedno źródło prawdy)."""

import os
import sys
from pathlib import Path

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_ENGINE_DIR))

from src.classes import class_list  # noqa: E402

ROOT = AI_ENGINE_DIR.parents[1]

# Paths (CSV zawierają ścieżki względem korzenia repo)
DATASET_DIR = ROOT / "dataset"
TRAIN_CSV = DATASET_DIR / "train.csv"
VAL_CSV = DATASET_DIR / "val.csv"
CROPS_DIR = DATASET_DIR / "crops"
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", str(Path(__file__).resolve().parent / "weights")))
BEST_WEIGHTS = WEIGHTS_DIR / "efficientnetv2_l_cars.pth"

# Model
MODEL_NAME = "tf_efficientnetv2_l"
CARS = class_list()
NUM_CLASSES = len(CARS)

# Training
SEED = 42
BATCH_SIZE = 16
NUM_EPOCHS = 40
WARMUP_EPOCHS = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
DROP_PATH_RATE = 0.05
# Lekka augmentacja (RandAugment: 1 operacja, magnituda 4); mocniejsza powodowała niedouczenie
AUTO_AUGMENT = "rand-m4-n1-mstd0.5"
RANDOM_ERASING_PROB = 0.05
# Backbone po odmrożeniu uczy się z lr * BACKBONE_LR_FACTOR
BACKBONE_LR_FACTOR = 0.5
NUM_WORKERS = 4
ACCUMULATION_STEPS = 2

# Scheduler
LR_FACTOR = 0.1
LR_PATIENCE = 3

# Early stopping
EARLY_STOPPING_PATIENCE = 8
