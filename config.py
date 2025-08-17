from pathlib import Path

DATA_PATH = Path("data/dataset.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# file path for the saved Keras model
# modern recommended format is ".keras" (replaces the old .h5 in most cases).
MODEL_PATH = MODELS_DIR / "financial_health_model.keras"

# evaluation results (test loss/accuracy) as JSON
METRICS_PATH = MODELS_DIR / "metrics.json"


# ------------------------ TRAINING HYPERPARAMS ------------------------

# Random seed: fixes initial randomness so experiments are repeatable
RANDOM_SEED = 42

# How many samples go through the GPU/CPU at once
BATCH_SIZE = 256

EPOCHS = 25

# Portion of training data to hold out for validation during training.
VAL_SPLIT = 0.15

# Early stopping: if validation loss doesn't improve for `PATIENCE` epochs,
# training halts and the best weights are restored automatically.
PATIENCE = 4


# ---------------------- TARGET / LABEL SPACE ----------------------

CLASSES = ["at_risk", "ok", "good"]
