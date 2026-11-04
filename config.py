import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset configuration
DATASET_DIR = os.path.join(BASE_DIR, "archive")
SAMPLE_TEST_DIR = os.path.join(DATASET_DIR, "6 test samples")

# Model configuration
MODELS_DIR = os.path.join(BASE_DIR, "models")
PRETRAINED_DIR = os.path.join(MODELS_DIR, "pretrained")
PRETRAINED_MODEL_PATH = os.path.join(PRETRAINED_DIR, "mobilenet_v2.pth")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")
LAST_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "last_checkpoint.pth")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")
EVALUATION_PATH = os.path.join(MODELS_DIR, "evaluation_results.json")

# Static directories
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOADS_DIR = os.path.join(STATIC_DIR, "uploads")
RESULTS_DIR = os.path.join(STATIC_DIR, "results")

# Ensure critical directories exist
for path in [MODELS_DIR, PRETRAINED_DIR, STATIC_DIR, UPLOADS_DIR, RESULTS_DIR]:
    os.makedirs(path, exist_ok=True)

# Image & Deep Learning parameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
DEFAULT_EPOCHS = 5
DEFAULT_LR = 0.001
EARLY_STOPPING_PATIENCE = 3
CONFIDENCE_THRESHOLD = 0.25  # Below this, flag out-of-distribution / uncertain prediction

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Config] Using device: {DEVICE}")
