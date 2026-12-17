
from ultralytics import YOLO
from pathlib import Path
import torch
import time

# ==========================================
# 1. DATASET PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "expanded_warning_lights" / "data.yaml"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

# ==========================================
# 2. SELECT TRAINING DEVICE
# ==========================================

if torch.cuda.is_available():
    device = 0
    print("GPU detected! Training using GPU.")
else:
    device = "cpu"
    print("GPU not detected. Training using CPU.")

# ==========================================
# 3. LOAD YOLOv8n MODEL
# ==========================================

print("\nLoading YOLOv8n model...")

model = YOLO("yolov8n.pt")

# ==========================================
# 4. TRAINING CONFIGURATION
# ==========================================

print("\nStarting model training...")

start_time = time.time()

results = model.train(
    data=str(DATA_PATH),

    epochs=7,
    imgsz=416,
    batch=4,

    device=device,
    workers=0,

    fraction=1.0,
    patience=5,

    pretrained=True,
    cache=False,

    project=str(BASE_DIR / "runs" / "detect"),
    name="warning_light_final",
    exist_ok=True,

    plots=True,
    save=True,
    val=True,
    verbose=True
)

# ==========================================
# 5. TRAINING TIME
# ==========================================

elapsed = (time.time() - start_time) / 60

print("\n================================")
print("       TRAINING COMPLETED!")
print("================================")

print(f"Total training time: {elapsed:.2f} minutes")

# ==========================================
# 6. BEST TRAINED MODEL
# ==========================================

best_model_path = (
    BASE_DIR
    / "runs"
    / "detect"
    / "warning_light_final"
    / "weights"
    / "best.pt"
)

print("\nBest trained model location:")
print(best_model_path)

print("\nYou can now use best.pt for warning light detection.")
