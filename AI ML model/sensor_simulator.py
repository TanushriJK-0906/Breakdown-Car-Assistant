
import random
import time
import json
import csv

from pathlib import Path
from datetime import datetime
from collections import deque

from aiml_module import analyze_sensor_readings


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

HISTORY_FILE = BASE_DIR / "sensor_history.csv"


# ==========================================
# SENSOR HISTORY
# ==========================================

# Keep the latest 6 readings for trend comparison.
sensor_history = deque(maxlen=6)

sensor_streaks = {
    "Engine Temperature": 0,
    "Battery Voltage": 0,
    "Engine RPM": 0,
    "Engine Load": 0
}


# ==========================================
# GENERATE SIMULATED SENSOR READINGS
# ==========================================

def generate_sensor_readings():

    scenario = random.choice([
        "NORMAL",
        "NORMAL",
        "OVERHEATING",
        "LOW BATTERY",
        "HIGH ENGINE LOAD"
    ])

    if scenario == "NORMAL":

        readings = {
            "rpm": random.randint(1500, 3500),
            "speed": random.randint(30, 100),
            "engine_temperature": round(random.uniform(85, 98), 1),
            "battery_voltage": round(random.uniform(12.5, 14.5), 2),
            "engine_load": random.randint(25, 75)
        }

    elif scenario == "OVERHEATING":

        readings = {
            "rpm": random.randint(1500, 3500),
            "speed": random.randint(20, 80),
            "engine_temperature": round(random.uniform(105, 120), 1),
            "battery_voltage": round(random.uniform(12.5, 14.5), 2),
            "engine_load": random.randint(40, 85)
        }

    elif scenario == "LOW BATTERY":

        readings = {
            "rpm": random.randint(1000, 3000),
            "speed": random.randint(0, 60),
            "engine_temperature": round(random.uniform(85, 98), 1),
            "battery_voltage": round(random.uniform(10.5, 11.7), 2),
            "engine_load": random.randint(20, 70)
        }

    else:

        readings = {
            "rpm": random.randint(3500, 6000),
            "speed": random.randint(50, 120),
            "engine_temperature": round(random.uniform(90, 105), 1),
            "battery_voltage": round(random.uniform(12.5, 14.5), 2),
            "engine_load": random.randint(95, 100)
        }

    return scenario, readings


# ==========================================
# SAVE SENSOR HISTORY
# ==========================================

def save_sensor_history(cycle, scenario, result):

    file_exists = HISTORY_FILE.exists()

    with open(
        HISTORY_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        if not file_exists:

            writer.writerow([
                "timestamp",
                "cycle",
                "scenario",
                "rpm",
                "speed",
                "engine_temperature",
                "battery_voltage",
                "engine_load",
                "vehicle_status",
                "alerts",
                "possible_faults"
            ])

        readings = result["sensor_readings"]

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            cycle,
            scenario,
            readings["rpm"],
            readings["speed"],
            readings["engine_temperature"],
            readings["battery_voltage"],
            readings["engine_load"],
            result["sensor_status"],
            json.dumps(result["alerts"]),
            json.dumps(result["possible_faults"])
        ])


# ==========================================
# DETECT REPEATED ABNORMAL READINGS
# ==========================================

def detect_repeated_faults(alerts):

    active_sensors = {
        alert["sensor"] for alert in alerts
    }

    repeated_faults = []

    for sensor in sensor_streaks:

        if sensor in active_sensors:

            sensor_streaks[sensor] += 1

        else:

            sensor_streaks[sensor] = 0

        if sensor_streaks[sensor] >= 3:

            repeated_faults.append(
                f"{sensor} has remained abnormal for "
                f"{sensor_streaks[sensor]} consecutive cycles."
            )

    return repeated_faults


# ==========================================
# CALCULATE AVERAGE
# ==========================================

def calculate_average(readings, sensor):

    values = [
        reading[sensor]
        for reading in readings
    ]

    return sum(values) / len(values)


# ==========================================
# IMPROVED SENSOR TREND ANALYSIS
# ==========================================

def analyze_sensor_trends(readings):

    sensor_history.append(readings.copy())

    if len(sensor_history) < 6:

        return [
            f"Collecting readings for trend analysis "
            f"({len(sensor_history)}/6)..."
        ]

    history = list(sensor_history)

    # Compare averages of the first and latest
    # three readings in the six-reading window.

    previous_readings = history[:3]
    latest_readings = history[3:]

    trends = []

    for sensor in [
        "engine_temperature",
        "battery_voltage",
        "rpm",
        "engine_load"
    ]:

        previous_average = calculate_average(
            previous_readings,
            sensor
        )

        latest_average = calculate_average(
            latest_readings,
            sensor
        )

        difference = latest_average - previous_average

        # Engine temperature trend
        if sensor == "engine_temperature":

            if difference >= 3:

                trends.append(
                    "WARNING: Engine temperature shows a "
                    f"sustained upward trend (+{difference:.2f} C)."
                )

            elif difference <= -3:

                trends.append(
                    "Engine temperature is trending downward "
                    f"({difference:.2f} C)."
                )

            else:

                trends.append(
                    "Engine temperature is relatively stable."
                )

        # Battery voltage trend
        elif sensor == "battery_voltage":

            if difference <= -0.25:

                trends.append(
                    "WARNING: Battery voltage shows a "
                    f"sustained downward trend ({difference:.2f} V)."
                )

            elif difference >= 0.25:

                trends.append(
                    "Battery voltage is trending upward "
                    f"(+{difference:.2f} V)."
                )

            else:

                trends.append(
                    "Battery voltage is relatively stable."
                )

        # RPM trend
        elif sensor == "rpm":

            if difference >= 500:

                trends.append(
                    f"Engine RPM is increasing (+{difference:.2f})."
                )

            elif difference <= -500:

                trends.append(
                    f"Engine RPM is decreasing ({difference:.2f})."
                )

            else:

                trends.append(
                    "Engine RPM is relatively stable."
                )

        # Engine load trend
        elif sensor == "engine_load":

            if difference >= 12:

                trends.append(
                    f"Engine load is increasing (+{difference:.2f})."
                )

            elif difference <= -12:

                trends.append(
                    f"Engine load is decreasing ({difference:.2f})."
                )

            else:

                trends.append(
                    "Engine load is relatively stable."
                )

    trends.append(
        "Trend results are based on simulated readings "
        "and are not confirmed mechanical faults."
    )

    return trends


# ==========================================
# START CONTINUOUS MONITORING
# ==========================================

def start_monitoring():

    print("=" * 60)
    print("          BREAKDOWN CAR ASSISTANT")
    print("          SIMULATED VEHICLE MONITORING")
    print("=" * 60)

    print("\nContinuous sensor monitoring started.")
    print("Sensor history will be saved automatically.")
    print("Trend analysis uses averages of 6 recent readings.")
    print("Press CTRL + C to stop monitoring.\n")

    cycle = 1

    try:

        while True:

            scenario, readings = generate_sensor_readings()

            result = analyze_sensor_readings(readings)

            if not result["success"]:

                print("Sensor analysis error:", result["message"])
                time.sleep(3)
                continue

            # Save readings
            save_sensor_history(cycle, scenario, result)

            # Repeated fault detection
            repeated_faults = detect_repeated_faults(
                result["alerts"]
            )

            # Improved trend analysis
            trends = analyze_sensor_trends(
                result["sensor_readings"]
            )

            print("\n" + "=" * 60)
            print(f"MONITORING CYCLE: {cycle}")
            print(f"Timestamp: {datetime.now()}")
            print(f"Simulated Condition: {scenario}")
            print("=" * 60)

            print("\nSENSOR READINGS")

            for sensor, value in result["sensor_readings"].items():

                print(f"{sensor}: {value}")

            print("\nVEHICLE STATUS:")
            print(result["sensor_status"])

            print("\nCURRENT ALERTS:")

            if result["alerts"]:

                for alert in result["alerts"]:

                    print(
                        f"[{alert['severity']}] "
                        f"{alert['sensor']}: "
                        f"{alert['message']}"
                    )

            else:

                print("No abnormal readings detected.")

            print("\nREPEATED FAULT DETECTION:")

            if repeated_faults:

                for fault in repeated_faults:

                    print("WARNING:", fault)

            else:

                print("No repeated abnormal readings detected.")

            print("\nSENSOR TREND ANALYSIS:")

            for trend in trends:

                print("-", trend)

            print("\nPOSSIBLE FAULTS:")

            if result["possible_faults"]:

                for fault in result["possible_faults"]:

                    print("-", fault)

            else:

                print("No possible faults detected.")

            print("\nSensor history saved to:")
            print(HISTORY_FILE)

            print("\n" + "-" * 60)

            cycle += 1

            time.sleep(3)

    except KeyboardInterrupt:

        print("\n\nMonitoring stopped by user.")
        print("Sensor history has been saved.")
        print("Thank you for using Breakdown Car Assistant!")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    start_monitoring()
