from pathlib import Path

# Paths
DATASET_DIR = Path(__file__).resolve().parents[3] / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
TRAIN_CSV = DATASET_DIR / "train.csv"
VAL_CSV = DATASET_DIR / "val.csv"
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
BEST_WEIGHTS = WEIGHTS_DIR / "efficientnetv2_l_cars.pth"

# Model
MODEL_NAME = "tf_efficientnetv2_l"
NUM_CLASSES = 66
IMAGE_SIZE = 384

# Training
BATCH_SIZE = 16
NUM_EPOCHS = 30
WARMUP_EPOCHS = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
ACCUMULATION_STEPS = 2

# Scheduler
LR_FACTOR = 0.1
LR_PATIENCE = 3

# Early stopping
EARLY_STOPPING_PATIENCE = 8

# Class list (order matters - must match label_id)
CARS = [
    ("Audi", "A3"),
    ("Audi", "A4"),
    ("Audi", "A5"),
    ("Audi", "A6"),
    ("Audi", "A8"),
    ("Audi", "Q5"),
    ("Audi", "Q7"),
    ("Audi", "TT"),
    ("BMW", "1 Series"),
    ("BMW", "3 Series"),
    ("BMW", "5 Series"),
    ("BMW", "7 Series"),
    ("BMW", "X3"),
    ("BMW", "X5"),
    ("BMW", "X6"),
    ("Mercedes-Benz", "C-Class"),
    ("Mercedes-Benz", "E-Class"),
    ("Mercedes-Benz", "S-Class"),
    ("Mercedes-Benz", "A-Class"),
    ("Mercedes-Benz", "GLC"),
    ("Mercedes-Benz", "GLE"),
    ("Volkswagen", "Golf"),
    ("Volkswagen", "Passat"),
    ("Volkswagen", "Polo"),
    ("Volkswagen", "Tiguan"),
    ("Volkswagen", "Touran"),
    ("Toyota", "Corolla"),
    ("Toyota", "Camry"),
    ("Toyota", "RAV4"),
    ("Toyota", "Yaris"),
    ("Toyota", "Avensis"),
    ("Ford", "Focus"),
    ("Ford", "Fiesta"),
    ("Ford", "Kuga"),
    ("Ford", "Mondeo"),
    ("Ford", "Mustang"),
    ("Opel", "Astra"),
    ("Opel", "Corsa"),
    ("Opel", "Insignia"),
    ("Opel", "Mokka"),
    ("Opel", "Zafira"),
    ("Renault", "Clio"),
    ("Renault", "Megane"),
    ("Renault", "Captur"),
    ("Renault", "Scenic"),
    ("Renault", "Talisman"),
    ("Skoda", "Octavia"),
    ("Skoda", "Superb"),
    ("Skoda", "Fabia"),
    ("Skoda", "Kodiaq"),
    ("Skoda", "Karoq"),
    ("Hyundai", "i30"),
    ("Hyundai", "Tucson"),
    ("Hyundai", "Santa Fe"),
    ("Hyundai", "Elantra"),
    ("Hyundai", "Kona"),
    ("Kia", "Ceed"),
    ("Kia", "Sportage"),
    ("Kia", "Sorento"),
    ("Kia", "Picanto"),
    ("Kia", "Stonic"),
    ("Peugeot", "208"),
    ("Peugeot", "308"),
    ("Peugeot", "3008"),
    ("Peugeot", "5008"),
    ("Peugeot", "508"),
]
