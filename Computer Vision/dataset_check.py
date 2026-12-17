import os

DATASET_PATH = os.path.join(
    "dataset",
    "dashboard_warning_lights"
)

for folder in ["train", "valid"]:
    image_path = os.path.join(DATASET_PATH, folder, "images")
    label_path = os.path.join(DATASET_PATH, folder, "labels")

    images = [f for f in os.listdir(image_path)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    labels = [f for f in os.listdir(label_path)
              if f.lower().endswith(".txt")]

    print(f"\n{folder.upper()} DATASET")
    print("Total images:", len(images))
    print("Total labels:", len(labels))

print("\nDataset checking completed!")