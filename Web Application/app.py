
import os
import sys
import json
import math
import re
import time
import gc
import threading
import urllib.request
import urllib.parse
import pandas as pd

from pathlib import Path
from importlib import import_module
from uuid import uuid4
from werkzeug.utils import secure_filename
from PIL import Image, ImageOps, UnidentifiedImageError

from flask import (
    Flask, render_template, request, send_from_directory,
    jsonify, session
)


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

app.secret_key = os.getenv(
    "SECRET_KEY",
    "temporary-local-key-change-this"
)

BASE_DIR = Path(__file__).resolve().parent
AIML_DIR = BASE_DIR.parent / "AI ML model"
DATA_DIR = BASE_DIR.parent / "Data Science"
COMPUTER_VISION_DIR = BASE_DIR.parent / "Computer Vision"

CV_MODEL_PATH = (
    COMPUTER_VISION_DIR
    / "runs"
    / "detect"
    / "warning_light_final"
    / "weights"
    / "best.pt"
)

CV_UPLOAD_DIR = BASE_DIR / "static" / "cv_uploads"
CV_RESULT_DIR = BASE_DIR / "static" / "cv_results"

ALLOWED_IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp"
}

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 640

CV_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CV_RESULT_DIR.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_SIZE

sys.path.insert(0, str(AIML_DIR))


# ==========================================
# MEMBER 1 - AI/ML CONNECTION
# ==========================================

try:
    _aiml_module = import_module("aiml_module")

    predict_symptoms = _aiml_module.predict_symptoms
    lookup_obd_code = _aiml_module.lookup_obd_code

    AIML_AVAILABLE = True
    AIML_ERROR = None

except Exception as error:
    predict_symptoms = None
    lookup_obd_code = None

    AIML_AVAILABLE = False
    AIML_ERROR = str(error)


# ==========================================
# MEMBER 1 - SENSOR SIMULATOR CONNECTION
# ==========================================

try:
    sensor_simulator = import_module("sensor_simulator")

    SENSOR_AVAILABLE = True
    SENSOR_ERROR = None

except Exception as error:
    sensor_simulator = None

    SENSOR_AVAILABLE = False
    SENSOR_ERROR = str(error)

sensor_cycle = 0


# ==========================================
# CENTRAL OLLAMA AI CONNECTION
# ==========================================

try:
    from ollama_service import (
        ask_ollama,
        is_ollama_configured
    )

    OLLAMA_AVAILABLE = bool(is_ollama_configured())

    OLLAMA_ERROR = (
        None
        if OLLAMA_AVAILABLE
        else "Ollama is not configured. Check Render environment variables."
    )

except Exception as error:
    ask_ollama = None
    is_ollama_configured = None

    OLLAMA_AVAILABLE = False
    OLLAMA_ERROR = str(error)


print(
    f"[Startup] Ollama configured: {OLLAMA_AVAILABLE}"
)

if not OLLAMA_AVAILABLE:
    print(f"[Startup] Ollama status: {OLLAMA_ERROR}")


# ==========================================
# MEMBER 3 - COMPUTER VISION CONNECTION
# ==========================================

_cv_model = None

CV_AVAILABLE = CV_MODEL_PATH.is_file()

CV_ERROR = (
    None
    if CV_AVAILABLE
    else f"Trained YOLO model not found: {CV_MODEL_PATH}"
)

# Prevent multiple simultaneous YOLO model loads/inferences
CV_SCAN_LOCK = threading.Lock()


def get_cv_model():
    """
    Load YOLO only when an image scan is requested.
    Keep one model instance in memory.
    """

    global _cv_model, CV_AVAILABLE, CV_ERROR

    if _cv_model is not None:
        return _cv_model

    if not CV_MODEL_PATH.is_file():
        CV_AVAILABLE = False

        CV_ERROR = (
            f"Trained YOLO model not found: {CV_MODEL_PATH}"
        )

        raise FileNotFoundError(CV_ERROR)

    try:
        # Limit PyTorch CPU thread usage.
        import torch

        torch.set_num_threads(1)

        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        from ultralytics import YOLO

        print("[Computer Vision] Loading YOLO model...")

        _cv_model = YOLO(str(CV_MODEL_PATH))

        CV_AVAILABLE = True
        CV_ERROR = None

        print("[Computer Vision] YOLO model loaded successfully.")

        return _cv_model

    except Exception as error:
        CV_AVAILABLE = False
        CV_ERROR = str(error)

        print(f"[Computer Vision Error] {error}")

        raise


def allowed_image(filename):
    return (
        Path(filename).suffix.lower()
        in ALLOWED_IMAGE_EXTENSIONS
    )


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_dashboard_image(uploaded_file, destination):
    """
    Resize uploaded dashboard image before YOLO inference.

    This reduces memory consumption for large mobile images.
    """

    try:
        uploaded_file.stream.seek(0)

        with Image.open(uploaded_file.stream) as image:

            # Correct image rotation from phone camera metadata.
            image = ImageOps.exif_transpose(image)

            # Convert to standard RGB.
            image = image.convert("RGB")

            # Resize while preserving aspect ratio.
            image.thumbnail(
                (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
                Image.Resampling.LANCZOS
            )

            # Save a compressed JPEG for inference.
            image.save(
                destination,
                format="JPEG",
                quality=85,
                optimize=True
            )

            return image.size

    except UnidentifiedImageError:
        raise ValueError(
            "The uploaded file is not a valid image."
        )

    except Image.DecompressionBombError:
        raise ValueError(
            "The image dimensions are too large."
        )


# ==========================================
# COLLECT PROJECT MODULE CONTEXT
# ==========================================

def collect_ollama_context(message, latest_prediction):

    message_lower = message.lower()

    context = {
        "latest_ai_ml_prediction": latest_prediction or None,
        "latest_computer_vision_scan": session.get(
            "latest_cv_scan"
        )
    }

    # OBD diagnostic code
    obd_match = re.search(
        r"\b([PBCU][0-9A-F]{4})\b",
        message.upper()
    )

    if obd_match and AIML_AVAILABLE and lookup_obd_code:

        code = obd_match.group(1)

        try:
            context["obd_diagnostic"] = {
                "code": code,
                "result": lookup_obd_code(code, "")
            }

        except Exception as error:
            context["obd_diagnostic"] = {
                "code": code,
                "error": str(error)
            }

    # Sensor information
    sensor_keywords = (
        "sensor",
        "temperature",
        "battery voltage",
        "engine rpm",
        "engine load",
        "overheating",
        "coolant temperature"
    )

    if SENSOR_AVAILABLE and any(
        word in message_lower for word in sensor_keywords
    ):

        try:
            scenario, readings = (
                sensor_simulator.generate_sensor_readings()
            )

            sensor_result = (
                sensor_simulator.analyze_sensor_readings(
                    readings
                )
            )

            context["sensor_monitoring"] = {
                "scenario": scenario,
                "analysis": sensor_result
            }

        except Exception as error:
            context["sensor_monitoring"] = {
                "error": str(error)
            }

    # Data Science analytics
    analytics_keywords = (
        "analytics",
        "complaint",
        "complaints",
        "trend",
        "manufacturer",
        "component",
        "crash",
        "fire",
        "historical data"
    )

    if any(
        word in message_lower
        for word in analytics_keywords
    ):

        analytics_files = {
            "year_wise_analysis": "year_wise_analysis.csv",
            "component_analysis": "advanced_component_analysis.csv",
            "manufacturer_safety": "manufacturer_safety_comparison.csv"
        }

        context["data_science_analytics"] = {}

        for label, filename in analytics_files.items():

            try:
                df = pd.read_csv(DATA_DIR / filename)

                context["data_science_analytics"][label] = {
                    "columns": list(df.columns),
                    "row_count": int(len(df)),
                    "sample_rows": (
                        df.head(8)
                        .fillna("")
                        .to_dict(orient="records")
                    )
                }

            except Exception as error:
                context["data_science_analytics"][label] = {
                    "error": str(error)
                }

    # Data Science forecasting and reports
    report_keywords = (
        "forecast",
        "forecasting",
        "future",
        "2025",
        "prediction accuracy",
        "mae",
        "rmse",
        "mape",
        "model performance",
        "report"
    )

    if any(
        word in message_lower
        for word in report_keywords
    ):

        try:
            predictions_df = pd.read_csv(
                DATA_DIR / "future_complaint_predictions.csv"
            )

            metrics_df = pd.read_csv(
                DATA_DIR / "prediction_model_metrics.csv"
            )

            context["data_science_forecast"] = {
                "forecast_rows": (
                    predictions_df.head(24)
                    .fillna("")
                    .to_dict(orient="records")
                ),
                "model_metrics": (
                    metrics_df.fillna("")
                    .to_dict(orient="records")
                )
            }

        except Exception as error:
            context["data_science_forecast"] = {
                "error": str(error)
            }

    # Mechanic finder
    if any(
        word in message_lower
        for word in (
            "mechanic",
            "garage",
            "service center",
            "service centre"
        )
    ):

        context["mechanic_finder"] = {
            "available_route": "/mechanics",
            "search_radius_km": 2,
            "note": (
                "Use the existing mechanic finder and "
                "browser location permission."
            )
        }

    return context


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# DASHBOARD
# ==========================================

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ==========================================
# AI FAULT PREDICTION
# ==========================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    result = None
    symptoms = ""

    if request.method == "POST":

        symptoms = request.form.get(
            "symptoms", ""
        ).strip()

        if not symptoms:

            result = {
                "success": False,
                "message": "Please enter vehicle symptoms."
            }

        elif not AIML_AVAILABLE:

            result = {
                "success": False,
                "message": "AI/ML module could not be loaded."
            }

        else:

            try:
                result = predict_symptoms(symptoms)

                if (
                    isinstance(result, dict)
                    and result.get("success")
                ):

                    session["latest_prediction"] = {
                        "symptoms": symptoms,
                        "result": result
                    }

            except Exception as error:

                result = {
                    "success": False,
                    "message": f"Prediction error: {error}"
                }

    return render_template(
        "prediction.html",
        result=result,
        symptoms=symptoms,
        aiml_available=AIML_AVAILABLE,
        aiml_error=AIML_ERROR
    )


# ==========================================
# AI VEHICLE REPAIR CHATBOT
# ==========================================

@app.route("/chatbot")
def chatbot():

    latest_prediction = session.get(
        "latest_prediction"
    )

    return render_template(
        "chatbot.html",
        latest_prediction=latest_prediction
    )


# ==========================================
# CHATBOT MESSAGE API - OLLAMA
# ==========================================

@app.route("/api/chatbot", methods=["POST"])
def chatbot_api():

    data = request.get_json(silent=True) or {}

    message = str(
        data.get("message", "")
    ).strip()

    if not message:

        return jsonify({
            "success": False,
            "response": "Please enter your question."
        }), 400

    if len(message) > 3000:

        return jsonify({
            "success": False,
            "response": "Please keep your message under 3000 characters."
        }), 400

    latest_prediction = session.get(
        "latest_prediction"
    )

    prediction_result = (
        latest_prediction.get("result", {})
        if latest_prediction
        else {}
    )

    predictions = prediction_result.get(
        "predictions", []
    )

    predicted_fault = "No prediction available yet."

    if predictions:

        first_prediction = predictions[0]

        predicted_fault = first_prediction.get(
            "fault",
            first_prediction.get(
                "category",
                "Possible vehicle fault"
            )
        )

    message_lower = message.lower()

    # Direct mechanic finder shortcut
    if any(
        word in message_lower
        for word in (
            "mechanic",
            "garage",
            "service center",
            "service centre"
        )
    ):

        return jsonify({
            "success": True,
            "response": (
                "Open the Nearby Mechanics page to search for garages "
                "within 2 km. Allow location access when your browser "
                "asks. The results come from the existing location-based "
                "search, not from invented AI locations."
            ),
            "route": "/mechanics",
            "prediction": predicted_fault
        })

    # Check Ollama configuration.
    ollama_ready = bool(
        OLLAMA_AVAILABLE and ask_ollama
    )

    if not ollama_ready:

        print(
            f"[Chatbot] Ollama unavailable. "
            f"Configuration: {OLLAMA_ERROR}"
        )

        return jsonify({
            "success": False,
            "response": (
                "The AI chatbot is currently unable to connect to "
                "Ollama. Please check the Ollama service, Cloudflare "
                "tunnel and Render environment variables. Your other "
                "project features are still available."
            ),
            "prediction": predicted_fault,
            "ai_provider": "Ollama unavailable",
            "ollama_available": False
        }), 503

    chat_history = session.get(
        "ollama_chat_history", []
    )

    if not isinstance(chat_history, list):
        chat_history = []

    module_context = collect_ollama_context(
        message,
        latest_prediction
    )

    try:

        print("[Chatbot] Sending user question to Ollama.")

        response = ask_ollama(
            user_message=message,
            module_context=module_context,
            chat_history=chat_history[-6:]
        )

        if (
            not isinstance(response, str)
            or not response.strip()
        ):

            raise RuntimeError(
                "Ollama returned an empty response."
            )

        response = response.strip()

        # Save only the most recent messages.
        chat_history.append({
            "user": message,
            "assistant": response
        })

        session["ollama_chat_history"] = chat_history[-8:]
        session.modified = True

        print("[Chatbot] Ollama response received successfully.")

        return jsonify({
            "success": True,
            "response": response,
            "prediction": predicted_fault,
            "ai_provider": "Ollama",
            "ollama_available": True
        })

    except Exception as error:

        print(f"[Ollama Chatbot Error] {error}")

        return jsonify({
            "success": False,
            "response": (
                "I could not get a response from the Ollama AI service. "
                "Please check that your Ollama computer is running, "
                "the Cloudflare tunnel is active, and the Render "
                "environment variables are correct. Please try again."
            ),
            "prediction": predicted_fault,
            "ai_provider": "Ollama connection error",
            "ollama_available": False
        }), 503


# ==========================================
# MEMBER 3 - DASHBOARD WARNING LIGHT SCANNER
# ==========================================

@app.route("/image-scan", methods=["GET", "POST"])
def image_scan():

    scan_result = None
    error_message = None

    if request.method == "POST":

        uploaded_file = request.files.get(
            "dashboard_image"
        )

        if (
            not uploaded_file
            or not uploaded_file.filename
        ):

            error_message = (
                "Please choose a dashboard image."
            )

        elif not allowed_image(uploaded_file.filename):

            error_message = (
                "Please upload a PNG, JPG, JPEG or WEBP image."
            )

        else:

            output_path = None
            input_path = None
            lock_acquired = False
            results = None

            try:

                # Prevent simultaneous YOLO scans.
                lock_acquired = CV_SCAN_LOCK.acquire(
                    blocking=False
                )

                if not lock_acquired:

                    raise RuntimeError(
                        "Another image scan is in progress. "
                        "Please wait and try again."
                    )

                unique_id = uuid4().hex

                output_name = (
                    f"{unique_id}_detected.jpg"
                )

                input_name = (
                    f"{unique_id}_processed.jpg"
                )

                input_path = CV_UPLOAD_DIR / input_name
                output_path = CV_RESULT_DIR / output_name

                # Check uploaded file size before processing.
                uploaded_file.stream.seek(0, os.SEEK_END)

                uploaded_size = uploaded_file.stream.tell()

                uploaded_file.stream.seek(0)

                if uploaded_size == 0:

                    raise ValueError(
                        "The uploaded image is empty."
                    )

                if uploaded_size > MAX_IMAGE_SIZE:

                    raise ValueError(
                        "Image size must be 10 MB or less."
                    )

                # Resize image to reduce inference memory.
                image_dimensions = preprocess_dashboard_image(
                    uploaded_file,
                    input_path
                )

                print(
                    f"[Image Scan] Processed image size: "
                    f"{image_dimensions}"
                )

                # Load model only when required.
                model = get_cv_model()

                print("[Image Scan] Starting YOLO inference.")

                results = model.predict(
                    source=str(input_path),
                    imgsz=416,
                    conf=0.25,
                    device="cpu",
                    half=False,
                    batch=1,
                    max_det=30,
                    verbose=False
                )

                if not results:

                    raise RuntimeError(
                        "The model did not return a prediction."
                    )

                result = results[0]

                detections = []

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(
                            box.cls[0].item()
                        )

                        confidence = float(
                            box.conf[0].item()
                        )

                        if isinstance(model.names, dict):

                            class_name = model.names.get(
                                class_id,
                                str(class_id)
                            )

                        else:

                            class_name = (
                                model.names[class_id]
                                if class_id < len(model.names)
                                else str(class_id)
                            )

                        detections.append({
                            "name": str(class_name),
                            "confidence": round(
                                confidence * 100, 1
                            )
                        })

                detections.sort(
                    key=lambda item: item["confidence"],
                    reverse=True
                )

                # Save annotated image.
                import cv2

                annotated_image = result.plot()

                saved = cv2.imwrite(
                    str(output_path),
                    annotated_image,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        85
                    ]
                )

                if not saved:

                    raise RuntimeError(
                        "Could not save the annotated prediction image."
                    )

                scan_result = {
                    "image_url": (
                        f"/static/cv_results/{output_name}"
                    ),
                    "detections": detections,
                    "count": len(detections),
                    "model": "YOLOv8",
                    "note": (
                        "These are model predictions, not confirmed "
                        "diagnoses. Have safety-critical warnings "
                        "checked by a qualified mechanic."
                    )
                }

                session["latest_cv_scan"] = {
                    "detections": detections,
                    "count": len(detections),
                    "model": "YOLOv8"
                }

                session.modified = True

                print(
                    f"[Image Scan] Completed. "
                    f"Detections: {len(detections)}"
                )

            except Exception as error:

                error_message = (
                    f"Image scanning failed: {error}"
                )

                print(
                    f"[Image Scan Error] {error}"
                )

            finally:

                results = None

                if input_path and input_path.exists():

                    try:
                        input_path.unlink()
                    except OSError:
                        pass

                # Release temporary memory.
                gc.collect()

                if lock_acquired:
                    CV_SCAN_LOCK.release()

    return render_template(
        "image_scan.html",
        scan_result=scan_result,
        error_message=error_message,
        cv_available=CV_AVAILABLE,
        cv_error=CV_ERROR
    )


# ==========================================
# OBD-II DIAGNOSTICS
# ==========================================

@app.route("/obd", methods=["GET", "POST"])
def obd():

    result = None
    code = ""
    manufacturer = ""

    if request.method == "POST":

        code = request.form.get(
            "code", ""
        ).strip().upper()

        manufacturer = request.form.get(
            "manufacturer", ""
        ).strip().upper()

        if not code:

            result = {
                "success": False,
                "message": "Please enter an OBD-II fault code."
            }

        elif not AIML_AVAILABLE:

            result = {
                "success": False,
                "message": "AI/ML module could not be loaded."
            }

        else:

            try:
                result = lookup_obd_code(
                    code,
                    manufacturer
                )

            except Exception as error:

                result = {
                    "success": False,
                    "message": f"OBD lookup error: {error}"
                }

    return render_template(
        "obd.html",
        result=result,
        code=code,
        manufacturer=manufacturer,
        aiml_available=AIML_AVAILABLE
    )


# ==========================================
# SENSOR MONITORING
# ==========================================

@app.route("/sensors", methods=["GET", "POST"])
def sensors():

    global sensor_cycle

    if not SENSOR_AVAILABLE:

        return render_template(
            "sensors.html",
            sensor_available=False,
            sensor_error=SENSOR_ERROR
        )

    try:

        scenario, readings = (
            sensor_simulator.generate_sensor_readings()
        )

        result = (
            sensor_simulator.analyze_sensor_readings(
                readings
            )
        )

        sensor_cycle += 1

        sensor_simulator.save_sensor_history(
            sensor_cycle,
            scenario,
            result
        )

        repeated_faults = (
            sensor_simulator.detect_repeated_faults(
                result["alerts"]
            )
        )

        trends = (
            sensor_simulator.analyze_sensor_trends(
                result["sensor_readings"]
            )
        )

        return render_template(
            "sensors.html",
            sensor_available=True,
            scenario=scenario,
            readings=result["sensor_readings"],
            result=result,
            repeated_faults=repeated_faults,
            trends=trends,
            cycle=sensor_cycle
        )

    except Exception as error:

        return render_template(
            "sensors.html",
            sensor_available=True,
            sensor_error=str(error)
        )


# ==========================================
# MEMBER 2 - DATA ANALYTICS
# ==========================================

@app.route("/analytics")
def analytics():

    try:

        year_df = pd.read_csv(
            DATA_DIR / "year_wise_analysis.csv"
        )

        component_df = pd.read_csv(
            DATA_DIR / "advanced_component_analysis.csv"
        )

        manufacturer_df = pd.read_csv(
            DATA_DIR / "manufacturer_safety_comparison.csv"
        )

        return render_template(
            "analytics.html",
            year_data=year_df.fillna("").to_dict(
                orient="records"
            ),
            component_data=component_df.fillna("").to_dict(
                orient="records"
            ),
            manufacturer_data=manufacturer_df.fillna("").to_dict(
                orient="records"
            ),
            analytics_error=None
        )

    except Exception as error:

        return render_template(
            "analytics.html",
            year_data=[],
            component_data=[],
            manufacturer_data=[],
            analytics_error=str(error)
        )


@app.route("/analytics/graphs/<path:filename>")
def analytics_graph(filename):

    return send_from_directory(
        DATA_DIR,
        filename
    )


# ==========================================
# PREDICTION REPORTS
# ==========================================

@app.route("/reports")
def reports():

    try:

        predictions_df = pd.read_csv(
            DATA_DIR / "future_complaint_predictions.csv"
        )

        metrics_df = pd.read_csv(
            DATA_DIR / "prediction_model_metrics.csv"
        )

        predictions = predictions_df.to_dict(
            orient="records"
        )

        metrics = dict(zip(
            metrics_df["metric"],
            metrics_df["value"]
        ))

        return render_template(
            "reports.html",
            predictions=predictions,
            metrics=metrics,
            reports_error=None
        )

    except Exception as error:

        return render_template(
            "reports.html",
            predictions=[],
            metrics={},
            reports_error=str(error)
        )


@app.route("/reports/graphs/<path:filename>")
def reports_graph(filename):

    return send_from_directory(
        DATA_DIR,
        filename
    )


# ==========================================
# NEARBY MECHANIC FINDER PAGE
# ==========================================

@app.route("/mechanics")
def mechanics():

    return render_template(
        "mechanics.html"
    )


# ==========================================
# DISTANCE CALCULATION
# ==========================================

def calculate_distance(
    lat1,
    lon1,
    lat2,
    lon2
):

    earth_radius = 6371

    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)

    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    difference_lat = lat2 - lat1
    difference_lon = lon2 - lon1

    a = (
        math.sin(difference_lat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(difference_lon / 2) ** 2
    )

    a = max(0, min(1, a))

    c = 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a)
    )

    return earth_radius * c


# ==========================================
# NEARBY MECHANICS API
# ==========================================

@app.route("/api/mechanics")
def nearby_mechanics():

    try:

        latitude = float(
            request.args.get("lat", "")
        )

        longitude = float(
            request.args.get("lon", "")
        )

        if not (
            math.isfinite(latitude)
            and math.isfinite(longitude)
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):

            return jsonify({
                "success": False,
                "error": "Invalid location coordinates."
            }), 400

    except (TypeError, ValueError):

        return jsonify({
            "success": False,
            "error": (
                "Please provide valid latitude and longitude."
            )
        }), 400

    search_radius_m = 2000

    overpass_query = f"""
    [out:json][timeout:25];
    (
        node(around:{search_radius_m},{latitude},{longitude})["amenity"="car_repair"];
        way(around:{search_radius_m},{latitude},{longitude})["amenity"="car_repair"];
        node(around:{search_radius_m},{latitude},{longitude})["shop"="car_repair"];
        way(around:{search_radius_m},{latitude},{longitude})["shop"="car_repair"];
    );
    out center tags;
    """

    request_data = urllib.parse.urlencode({
        "data": overpass_query
    }).encode("utf-8")

    overpass_servers = [
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
        "https://lz4.overpass-api.de/api/interpreter",
        "https://overpass-api.de/api/interpreter"
    ]

    osm_data = None
    successful_server = None
    server_errors = []

    for api_url in overpass_servers:

        for attempt in range(2):

            try:

                api_request = urllib.request.Request(
                    api_url,
                    data=request_data,
                    headers={
                        "User-Agent": "BreakdownCarAssistant/1.0",
                        "Content-Type": (
                            "application/x-www-form-urlencoded"
                        ),
                        "Accept": "application/json"
                    },
                    method="POST"
                )

                with urllib.request.urlopen(
                    api_request,
                    timeout=35
                ) as response:

                    raw_response = (
                        response.read().decode("utf-8")
                    )

                candidate_data = json.loads(
                    raw_response
                )

                if (
                    not isinstance(candidate_data, dict)
                    or not isinstance(
                        candidate_data.get("elements"),
                        list
                    )
                ):

                    raise ValueError(
                        "Invalid Overpass JSON response."
                    )

                osm_data = candidate_data
                successful_server = api_url

                print(
                    f"Mechanic search successful: {api_url}"
                )

                break

            except Exception as error:

                error_message = (
                    f"{api_url}: {error}"
                )

                server_errors.append(error_message)

                print(
                    f"Mechanic server failed: {error_message}"
                )

                if attempt == 0:
                    time.sleep(1)

        if osm_data is not None:
            break

    if osm_data is None:

        return jsonify({
            "success": False,
            "error": (
                "All mechanic search servers are temporarily "
                "unavailable. Please use Google Maps or try again later."
            ),
            "details": server_errors
        }), 502

    mechanics_list = []
    processed_elements = set()

    for element in osm_data.get("elements", []):

        element_id = (
            element.get("type"),
            element.get("id")
        )

        if element_id in processed_elements:
            continue

        processed_elements.add(element_id)

        tags = element.get("tags", {})

        if (
            "lat" in element
            and "lon" in element
        ):

            mechanic_lat = element["lat"]
            mechanic_lon = element["lon"]

        elif "center" in element:

            mechanic_lat = element["center"]["lat"]
            mechanic_lon = element["center"]["lon"]

        else:
            continue

        distance = calculate_distance(
            latitude,
            longitude,
            mechanic_lat,
            mechanic_lon
        )

        if distance > 2:
            continue

        address_parts = [
            tags.get("addr:housenumber"),
            tags.get("addr:street"),
            tags.get("addr:suburb"),
            tags.get("addr:city")
        ]

        address = ", ".join(
            str(part)
            for part in address_parts
            if part
        ) or "Address not listed in OpenStreetMap"

        mechanics_list.append({
            "name": tags.get(
                "name",
                "Mechanic / Garage"
            ),
            "address": address,
            "latitude": mechanic_lat,
            "longitude": mechanic_lon,
            "distance_km": round(distance, 2),
            "type": (
                tags.get("amenity")
                or tags.get("shop")
                or "car_repair"
            )
        })

    mechanics_list.sort(
        key=lambda item: item["distance_km"]
    )

    return jsonify({
        "success": True,
        "count": len(mechanics_list),
        "mechanics": mechanics_list[:20],
        "search_radius_km": 2,
        "server_used": successful_server
    })


# ==========================================
# FILE SIZE ERROR HANDLER
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "Image is too large. Maximum allowed size is 10 MB."
    }), 413


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("=" * 55)
    print("          BREAKDOWN CAR ASSISTANT")
    print("=" * 55)

    print(
        "AI/ML Module:",
        "Connected successfully"
        if AIML_AVAILABLE
        else AIML_ERROR
    )

    print(
        "Sensor Simulator:",
        "Connected successfully"
        if SENSOR_AVAILABLE
        else SENSOR_ERROR
    )

    print(
        "Ollama AI:",
        "Configured successfully"
        if OLLAMA_AVAILABLE
        else OLLAMA_ERROR
    )

    print(
        "Computer Vision:",
        "Model file found"
        if CV_AVAILABLE
        else CV_ERROR
    )

    print("Computer Vision Route: /image-scan")
    print("Data Folder:", DATA_DIR)
    print("Chatbot Route: /chatbot")
    print("Chatbot API: /api/chatbot")
    print("AI Provider: Local Ollama")
    print("Analytics Route: /analytics")
    print("Reports Route: /reports")
    print("Mechanic Finder: /mechanics")
    print("Mechanic Search Radius: 2 km")

    print("=" * 55)

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=False
    )
