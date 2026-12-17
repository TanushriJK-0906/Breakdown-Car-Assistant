
import cv2
import os

# Dataset image folder
IMAGE_FOLDER = os.path.join(
    "dataset",
    "dashboard_warning_lights",
    "train",
    "images"
)

# Get the first available image
images = os.listdir(IMAGE_FOLDER)

if not images:
    print("No images found!")
else:
    image_path = os.path.join(IMAGE_FOLDER, images[0])

    # Read image using OpenCV
    image = cv2.imread(image_path)

    if image is not None:
        # Resize image
        resized = cv2.resize(image, (640, 640))

        # Convert BGR to RGB
        processed = cv2.cvtColor(
            resized, cv2.COLOR_BGR2RGB
        )

        print("Image processing successful!")
        print("Original image:", image.shape)
        print("Processed image:", processed.shape)
    else:
        print("Unable to read image!")
