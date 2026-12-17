
import os
import io
import gc
import base64
import threading

from pathlib import Path
from flask import Flask, request, jsonify
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

# Project location
BASE_DIR = Path(__file__).resolve().parent

# Trained YOLO model
MODEL_PATH = (
    BASE_DIR
    / "Computer Vision"
    / "runs"
    / "detect"
    / "warning_light_final"
    / "weights"
    / "best.pt"
)

# Security token
TOKEN = os.environ.get("CV_PROXY_TOKEN", "").strip()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

model = None
model_lock = threading.Lock()


def get_model():
    global model

    if model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"YOLO model not found: {MODEL_PATH}"
            )

        import torch

        torch.set_num_threads(1)

        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        model = YOLO(str(MODEL_PATH))

    return model


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "model_exists": MODEL_PATH.is_file()
    })


@app.route("/scan", methods=["POST"])
def scan():

    if not TOKEN:
        return jsonify({
            "error": "CV_PROXY_TOKEN is not configured"
        }), 503

    if request.headers.get("Authorization") != f"Bearer {TOKEN}":
        return jsonify({
            "error": "Unauthorized"
        }), 401

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded"
        }), 400

    try:
        image = Image.open(
            request.files["image"].stream
        )

        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((640, 640))

        with model_lock:

            detector = get_model()

            results = detector.predict(
                image,
                imgsz=416,
                conf=0.25,
                device="cpu",
                half=False,
                max_det=30,
                verbose=False
            )

            result = results[0]
            detections = []

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                detections.append({
                    "class": result.names[class_id],
                    "confidence": round(confidence, 4)
                })

            # Generate annotated image
            annotated = result.plot()

            annotated_image = Image.fromarray(
                annotated[:, :, ::-1]
            )

            output = io.BytesIO()

            annotated_image.save(
                output,
                format="JPEG",
                quality=85
            )

            encoded_image = base64.b64encode(
                output.getvalue()
            ).decode("ascii")

            response = {
                "success": True,
                "detections": detections,
                "count": len(detections),
                "annotated_image": encoded_image
            }

            del results
            del result
            gc.collect()

        return jsonify(response)

    except UnidentifiedImageError:
        return jsonify({
            "error": "Invalid image file"
        }), 400

    except Exception as error:

        app.logger.exception("Image scanning failed")

        return jsonify({
            "error": str(error)
        }), 500


@app.errorhandler(413)
def too_large(error):
    return jsonify({
        "error": "Image must be under 10 MB"
    }), 413


if __name__ == "__main__":

    if not TOKEN:
        raise RuntimeError(
            "Set CV_PROXY_TOKEN before starting."
        )

    print("Loading YOLO image scanning service...")

    get_model()

    print("YOLO model loaded successfully.")
    print("Image scanning service running on port 8766.")

    app.run(
        host="127.0.0.1",
        port=8766,
        debug=False,
        threaded=True
    )
