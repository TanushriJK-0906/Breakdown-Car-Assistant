
import json
import sqlite3
import math
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "cleaned_car_faults.csv"
JSON_PATH = BASE_DIR / "automotive_faults (AIML fault prediction).json"

DTC_DB_PATH = (
    BASE_DIR
    / "dtc-database"
    / "data"
    / "dtc_codes.db"
)


# ==========================================
# LOAD DATASET
# ==========================================

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV dataset not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

required_columns = {"category", "subcategory", "symptoms"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"CSV must contain these columns: {required_columns}"
    )

df = df.dropna(subset=["symptoms", "subcategory"]).copy()

df["symptoms"] = df["symptoms"].astype(str)
df["subcategory"] = df["subcategory"].astype(str)
df["category"] = df["category"].astype(str)


# ==========================================
# EVERYDAY LANGUAGE SUPPORT
# ==========================================

# These phrases expand common descriptions into
# symptom wording found in the existing dataset.

EVERYDAY_SYMPTOMS = {
    "car not starting": (
        "engine does not crank, difficulty starting engine, "
        "engine won't start, clicking sound when starting, "
        "starter motor, battery replacement"
    ),

    "car won't start": (
        "engine does not crank, difficulty starting engine, "
        "engine won't start, clicking sound when starting, "
        "starter motor, battery replacement"
    ),

    "vehicle won't start": (
        "engine does not crank, difficulty starting engine, "
        "engine won't start, starter motor, battery replacement"
    ),

    "not starting in the morning": (
        "hard starting in cold weather, difficulty starting engine, "
        "engine cranks slowly, battery replacement"
    ),

    "battery is dead": (
        "low voltage, battery warning light on, "
        "engine cranks slowly, clicking sound when starting, "
        "charging system"
    ),

    "dead battery": (
        "low voltage, battery warning light on, "
        "engine cranks slowly, clicking sound when starting, "
        "charging system"
    ),

    "battery problem": (
        "low voltage, battery warning light on, "
        "dim headlights, charging system"
    ),

    "car is shaking": (
        "engine vibration, vehicle vibration at high speeds, "
        "rough idle, driveline vibration"
    ),

    "car shakes": (
        "engine vibration, vehicle vibration at high speeds, "
        "rough idle, driveline vibration"
    ),

    "engine shaking": (
        "engine vibration, rough idle, excessive engine movement"
    ),

    "strange noise from engine": (
        "loud engine noise, engine knocking noise, "
        "squealing noise from engine bay, rough idle"
    ),

    "weird noise": (
        "unusual noise, loud engine noise, whining noise, "
        "grinding noise, clunking noise"
    ),

    "car making noise": (
        "unusual noise, loud engine noise, whining noise, "
        "grinding noise, clunking noise"
    ),

    "brakes are weak": (
        "soft brake pedal, spongy brake pedal, hard brake pedal"
    ),

    "brakes not working properly": (
        "soft brake pedal, spongy brake pedal, "
        "brake fluid leak, brake warning light on"
    ),

    "brake problem": (
        "soft brake pedal, spongy brake pedal, "
        "brake fluid leak, brake dragging"
    ),

    "car is overheating": (
        "engine overheating, temperature gauge in red zone, "
        "coolant leaks under the vehicle"
    ),

    "engine getting hot": (
        "engine overheating, temperature gauge in red zone, "
        "radiator cooling fan, coolant leak"
    ),

    "coolant is leaking": (
        "coolant leak under vehicle, visible coolant puddle, "
        "coolant leak near front of engine"
    ),

    "ac not working": (
        "AC system not working, warm air from AC vents, "
        "no cold air from vents"
    ),

    "ac not cooling": (
        "warm air from vents, no cold air from vents, "
        "AC system not cooling"
    ),

    "air conditioner not cooling": (
        "warm air from AC vents, no cold air from vents, "
        "AC system not cooling"
    ),

    "car losing power": (
        "loss of power, poor engine performance, "
        "poor acceleration, engine performance issues"
    ),

    "low pickup": (
        "poor acceleration, loss of power, engine performance issues"
    ),

    "car jerking": (
        "engine misfires, engine hesitates on acceleration, "
        "transmission slipping, shuddering during acceleration"
    ),

    "engine misfiring": (
        "engine misfires, rough idle, poor engine performance"
    ),

    "car stopping suddenly": (
        "engine stalls, stalling at idle, engine stalls at high speeds"
    ),

    "engine stopping": (
        "engine stalls, stalling at idle, engine stalls at high speeds"
    ),

    "steering is hard": (
        "stiff steering wheel, whining noise when turning"
    ),

    "steering noise": (
        "noise when turning steering wheel, "
        "whining noise when turning"
    ),

    "tyres wearing unevenly": (
        "uneven tire wear, vibration while driving"
    ),

    "tire pressure warning": (
        "TPMS warning light on, low tire pressure"
    ),

    "window not opening": (
        "window does not move, window moves intermittently, "
        "window stuck in one position"
    ),

    "wipers not working": (
        "wipers not working, wipers operate intermittently"
    ),

    "smoke from exhaust": (
        "black smoke from exhaust, blue smoke from exhaust"
    ),

    "bad smell from exhaust": (
        "rotten egg smell from exhaust, exhaust smell in cabin"
    ),

    "fuel smell": (
        "fuel odor from vehicle, fuel odor inside vehicle"
    ),

    "oil leaking": (
        "oil leak around valve cover, oil leaks, "
        "burning oil smell from engine bay"
    ),

    "gear shifting problem": (
        "difficulty shifting gears, delayed shifting, "
        "transmission slipping, erratic shifting"
    ),

    "gears not changing": (
        "transmission won't shift gears, delayed shifting, "
        "difficulty shifting gears"
    ),

    "clutch problem": (
        "soft clutch pedal, clutch pedal feels spongy, "
        "clutch slipping, difficulty engaging gears"
    )
}


def expand_everyday_language(user_input):
    """
    Add dataset-related terms for common everyday
    descriptions while retaining the original input.
    """

    text = user_input.lower()
    expanded_terms = []

    for phrase, replacement in EVERYDAY_SYMPTOMS.items():

        pattern = r"\b" + re.escape(phrase) + r"\b"

        if re.search(pattern, text):
            expanded_terms.append(replacement)

    if expanded_terms:
        return user_input + " " + " ".join(expanded_terms)

    return user_input


# ==========================================
# TF-IDF MODEL
# ==========================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_matrix = vectorizer.fit_transform(df["symptoms"])


# ==========================================
# LOAD JSON DIAGNOSIS DATA
# ==========================================

fault_data = {}

if JSON_PATH.exists():

    with open(JSON_PATH, "r", encoding="utf-8") as file:
        fault_data = json.load(file)


# ==========================================
# GET DIAGNOSIS STEPS
# ==========================================

def get_diagnosis_steps(fault_name):

    results = []

    def search_json(data):

        if isinstance(data, dict):

            name = (
                data.get("subcategory")
                or data.get("fault")
                or data.get("name")
                or data.get("component")
            )

            if name and str(name).lower() == fault_name.lower():

                steps = (
                    data.get("diagnosis_steps")
                    or data.get("steps")
                    or data.get("diagnosis")
                    or data.get("repair_steps")
                )

                if steps:
                    results.append(steps)

            for value in data.values():
                search_json(value)

        elif isinstance(data, list):

            for item in data:
                search_json(item)

    search_json(fault_data)

    if results:
        return results[0]

    return [
        "Inspect the affected vehicle component.",
        "Check related wiring and connections.",
        "Perform further diagnostic testing.",
        "Consult a qualified mechanic before repairs."
    ]


# ==========================================
# SYMPTOM-BASED FAULT PREDICTION
# ==========================================

def predict_symptoms(user_input):

    if not isinstance(user_input, str) or not user_input.strip():

        return {
            "success": False,
            "message": "Please enter vehicle symptoms."
        }

    original_input = user_input.strip()

    expanded_input = expand_everyday_language(original_input)

    user_vector = vectorizer.transform([expanded_input])

    similarities = cosine_similarity(
        user_vector,
        tfidf_matrix
    ).flatten()

    top_indices = similarities.argsort()[::-1]

    predictions = []
    selected_faults = set()

    # Check more rows to avoid duplicate fault results.
    for index in top_indices:

        score = float(similarities[index])

        # Lower threshold for expanded everyday wording.
        if score < 0.25:
            continue

        row = df.iloc[index]
        fault_name = row["subcategory"]

        # Do not show the same fault more than once.
        if fault_name in selected_faults:
            continue

        selected_faults.add(fault_name)

        predictions.append({
            "category": row["category"],
            "fault": fault_name,
            "similarity": round(score * 100, 2),
            "diagnosis_steps": get_diagnosis_steps(fault_name)
        })

        if len(predictions) == 3:
            break

    if not predictions:

        return {
            "success": False,
            "message": (
                "No sufficiently similar fault was found. "
                "Please describe the symptoms in more detail."
            )
        }

    return {
        "success": True,
        "input_symptoms": original_input,
        "predictions": predictions,
        "note": (
            "Similarity scores indicate text similarity, "
            "not confirmed fault probabilities. "
            "These are possible faults and require proper "
            "vehicle inspection for confirmation."
        )
    }


# ==========================================
# OBD-II FAULT CODE LOOKUP
# ==========================================

def lookup_obd_code(code, manufacturer):

    code = code.strip().upper()
    manufacturer = manufacturer.strip().upper()

    if not code or not manufacturer:

        return {
            "success": False,
            "message": "Enter both fault code and manufacturer."
        }

    if not DTC_DB_PATH.exists():

        return {
            "success": False,
            "message": f"OBD-II database not found: {DTC_DB_PATH}"
        }

    connection = None

    try:

        connection = sqlite3.connect(str(DTC_DB_PATH))
        cursor = connection.cursor()

        cursor.execute("""
            SELECT code, manufacturer, description, is_generic
            FROM dtc_definitions
            WHERE code = ?
            AND manufacturer = ?
            AND locale = 'en'
            LIMIT 1
        """, (code, manufacturer))

        result = cursor.fetchone()

        if not result:

            cursor.execute("""
                SELECT code, manufacturer, description, is_generic
                FROM dtc_definitions
                WHERE code = ?
                AND is_generic = 1
                AND locale = 'en'
                LIMIT 1
            """, (code,))

            result = cursor.fetchone()

        if result:

            return {
                "success": True,
                "code": result[0],
                "manufacturer": result[1],
                "description": result[2],
                "is_generic": bool(result[3])
            }

        return {
            "success": False,
            "message": (
                f"Fault code {code} was not found "
                f"for {manufacturer} or as a generic code."
            )
        }

    except sqlite3.Error as error:

        return {
            "success": False,
            "message": f"Database error: {error}"
        }

    finally:

        if connection:
            connection.close()


# ==========================================
# SIMULATED VEHICLE SENSOR ANALYSIS
# ==========================================

def analyze_sensor_readings(sensor_data):

    required_sensors = [
        "rpm",
        "speed",
        "engine_temperature",
        "battery_voltage",
        "engine_load"
    ]

    for sensor in required_sensors:

        if sensor not in sensor_data:

            return {
                "success": False,
                "message": f"Missing sensor reading: {sensor}"
            }

        try:

            value = float(sensor_data[sensor])

            if not math.isfinite(value):
                raise ValueError

        except (TypeError, ValueError):

            return {
                "success": False,
                "message": f"Invalid sensor reading: {sensor}"
            }

    readings = {
        sensor: float(sensor_data[sensor])
        for sensor in required_sensors
    }

    limits = {
        "rpm": (0, 10000),
        "speed": (0, 300),
        "engine_temperature": (0, 160),
        "battery_voltage": (0, 20),
        "engine_load": (0, 100)
    }

    for sensor, value in readings.items():

        minimum, maximum = limits[sensor]

        if not minimum <= value <= maximum:

            return {
                "success": False,
                "message": f"Reading outside valid range: {sensor}"
            }

    alerts = []
    possible_faults = []

    temperature = readings["engine_temperature"]
    voltage = readings["battery_voltage"]
    rpm = readings["rpm"]
    engine_load = readings["engine_load"]

    # Engine temperature
    if temperature >= 110:

        alerts.append({
            "sensor": "Engine Temperature",
            "severity": "HIGH",
            "message": "Engine overheating detected."
        })

        possible_faults.append(
            "Possible cooling system problem."
        )

    elif temperature >= 100:

        alerts.append({
            "sensor": "Engine Temperature",
            "severity": "MEDIUM",
            "message": "Engine temperature is higher than normal."
        })

        possible_faults.append(
            "Check coolant level and radiator."
        )

    # Battery voltage
    if voltage < 11.8:

        alerts.append({
            "sensor": "Battery Voltage",
            "severity": "HIGH",
            "message": "Battery voltage is too low."
        })

        possible_faults.append(
            "Possible weak battery or charging system problem."
        )

    elif voltage > 15:

        alerts.append({
            "sensor": "Battery Voltage",
            "severity": "HIGH",
            "message": "Battery voltage is too high."
        })

        possible_faults.append(
            "Possible alternator or voltage regulator problem."
        )

    # RPM
    if rpm > 6500:

        alerts.append({
            "sensor": "Engine RPM",
            "severity": "MEDIUM",
            "message": "Engine RPM is unusually high."
        })

        possible_faults.append(
            "Check engine load and driving conditions."
        )

    # Engine load
    if engine_load >= 95:

        alerts.append({
            "sensor": "Engine Load",
            "severity": "MEDIUM",
            "message": "Engine is operating under very high load."
        })

        possible_faults.append(
            "Possible excessive engine load or mechanical resistance."
        )

    # Overall status
    if any(alert["severity"] == "HIGH" for alert in alerts):

        status = "HIGH RISK"

    elif alerts:

        status = "WARNING"

    else:

        status = "NORMAL"

    return {
        "success": True,
        "sensor_readings": readings,
        "sensor_status": status,
        "vehicle_status": status,
        "alerts": alerts,
        "possible_faults": possible_faults,
        "note": (
            "This is rule-based analysis of supplied or simulated "
            "sensor readings, not confirmation of an actual vehicle fault."
        )
    }


# ==========================================
# MODULE TESTING
# ==========================================

if __name__ == "__main__":

    print("\n======================================")
    print(" BREAKDOWN CAR ASSISTANT - AI/ML")
    print("======================================")

    print("\n1. EVERYDAY LANGUAGE TESTS")

    test_symptoms = [
        "car not starting",
        "battery is dead",
        "car is shaking",
        "strange noise from engine",
        "AC not cooling",
        "car is overheating"
    ]

    for symptom in test_symptoms:

        print("\nUser description:", symptom)

        result = predict_symptoms(symptom)

        print(json.dumps(result, indent=4))

    print("\n2. OBD-II FAULT CODE LOOKUP")

    dtc_result = lookup_obd_code(
        "P0301",
        "TOYOTA"
    )

    print(json.dumps(dtc_result, indent=4))

    print("\n3. SIMULATED SENSOR ANALYSIS")

    sample_readings = {
        "rpm": 5000,
        "speed": 80,
        "engine_temperature": 115,
        "battery_voltage": 11.5,
        "engine_load": 98
    }

    sensor_result = analyze_sensor_readings(
        sample_readings
    )

    print(json.dumps(sensor_result, indent=4))
