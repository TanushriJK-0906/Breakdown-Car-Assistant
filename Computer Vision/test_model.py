
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

# Trained model
MODEL_PATH = (
    BASE_DIR / "runs" /
    "warning_light_detection-2" /
    "weights" / "best.pt"
)

# Validation images
IMAGE_FOLDER = (
    BASE_DIR / "dataset" /
    "dashboard_warning_lights" /
    "valid" / "images"
)

if not MODEL_PATH.exists():
    print("Trained model not found!")
    exit()

if not IMAGE_FOLDER.exists():
    print("Validation image folder not found!")
    exit()

model = YOLO(str(MODEL_PATH))

print("Starting 25% confidence testing...\n")

results = model.predict(
    source=str(IMAGE_FOLDER),
    conf=0.25,
    imgsz=960,
    max_det=3,
    save=True,
    verbose=False,
    project=str(BASE_DIR / "runs" / "detect"),
    name="confidence_25"
)

detected_images = 0
missed_images = 0
total_boxes = 0

for result in results:
    image_name = Path(result.path).name

    print("\nTesting:", image_name)

    if result.boxes is not None and len(result.boxes) > 0:
        detected_images += 1

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            label = result.names[class_id]

            total_boxes += 1

            print(
                f"Detected: {label} "
                f"| Confidence: {confidence * 100:.2f}%"
            )
    else:
        missed_images += 1
        print("No warning light detected.")

print("\n========== FINAL RESULTS ==========")
print("Images with detections:", detected_images)
print("Images without detections:", missed_images)
print("Total detected boxes:", total_boxes)
print("Results saved inside runs/detect/confidence_25")
