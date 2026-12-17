
import cv2
import os

base = os.path.join("dataset", "dashboard_warning_lights")

image_folder = os.path.join(base, "train", "images")
label_folder = os.path.join(base, "train", "labels")

image_files = os.listdir(image_folder)

for filename in image_files:
    name = os.path.splitext(filename)[0]
    label_path = os.path.join(label_folder, name + ".txt")

    if os.path.exists(label_path):
        image_path = os.path.join(image_folder, filename)
        image = cv2.imread(image_path)

        if image is None:
            continue

        height, width = image.shape[:2]

        with open(label_path, "r") as file:
            for line in file:
                values = line.split()
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])

                x1 = int((x - w / 2) * width)
                y1 = int((y - h / 2) * height)
                x2 = int((x + w / 2) * width)
                y2 = int((y + h / 2) * height)

                cv2.rectangle(
                    image, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

                cv2.putText(
                    image, f"Class {class_id}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )

        cv2.imshow("YOLO Annotation", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        break
