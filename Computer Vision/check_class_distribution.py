
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "dashboard_warning_lights"

CLASS_NAMES = [
    "Airbag Indicator Light",
    "ABS Warning Light",
    "Automatic Shift Lock",
    "Battery Alert Light",
    "Brake Warning Light",
    "Engine Temperature Warning Light",
    "Check Engine Light",
    "Fog Lamp Indicator Light",
    "Lane Departure Warning Light",
    "Low Fuel Indicator Light",
    "Oil Pressure Warning Light",
    "Seat Belt Reminder Light",
    "Security Indicator Light",
    "Tire Pressure Warning Light",
    "Traction Control Light",
    "Traction Control Malfunction Light",
    "Transmission Temperature Warning Light",
    "Washer Fluid Indicator Light"
]

for folder in ["train", "valid"]:

    label_folder = DATASET_DIR / folder / "labels"
    counts = Counter()

    for file in label_folder.glob("*.txt"):
        with open(file, "r") as f:
            for line in f:
                parts = line.strip().split()

                if parts:
                    class_id = int(parts[0])
                    counts[class_id] += 1

    print(f"\n========== {folder.upper()} CLASS DISTRIBUTION ==========")

    for class_id, name in enumerate(CLASS_NAMES):
        print(f"{name}: {counts[class_id]}")

    print("Total annotated objects:", sum(counts.values()))

print("\nClass distribution check completed!")
