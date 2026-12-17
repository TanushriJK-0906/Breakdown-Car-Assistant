
import json
import sqlite3
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# FILE PATHS
# ==========================================

database_path = r"C:\Users\puru1\Downloads\breakdown car analysis\AI ML model\dtc-database\data\dtc_codes.db"

# ==========================================
# LOAD SYMPTOM DATASET
# ==========================================

data = pd.read_csv("cleaned_car_faults.csv")

with open(
    "automotive_faults (AIML fault prediction).json",
    "r",
    encoding="utf-8"
) as file:
    original_data = json.load(file)

# ==========================================
# PREPARE SYMPTOM PREDICTION MODEL
# ==========================================

symptoms = data["symptoms"].fillna("")

vectorizer = TfidfVectorizer()
feature_matrix = vectorizer.fit_transform(symptoms)

# ==========================================
# OBD-II FAULT CODE IDENTIFICATION
# ==========================================

def obd_lookup():

    code = input("\nEnter OBD-II fault code: ").strip().upper()

    manufacturer = input(
        "Enter car manufacturer: "
    ).strip().upper()

    if not code or not manufacturer:
        print("\nPlease enter both fault code and manufacturer.")
        return

    try:
        connection = sqlite3.connect(database_path)
        cursor = connection.cursor()

        # Search manufacturer-specific code
        cursor.execute("""
            SELECT code, manufacturer, description, is_generic
            FROM dtc_definitions
            WHERE code = ?
            AND manufacturer = ?
            AND locale = 'en'
            LIMIT 5
        """, (code, manufacturer))

        results = cursor.fetchall()

        # Search generic code if no manufacturer match
        if not results:
            cursor.execute("""
                SELECT code, manufacturer, description, is_generic
                FROM dtc_definitions
                WHERE code = ?
                AND is_generic = 1
                AND locale = 'en'
                LIMIT 5
            """, (code,))

            results = cursor.fetchall()

        print("\n===== OBD-II FAULT CODE DETAILS =====")

        if results:

            for result in results:

                print("\nCode:", result[0])
                print("Manufacturer:", result[1])
                print("Description:", result[2])

                print(
                    "Generic Code:",
                    "Yes" if result[3] else "No"
                )

        else:
            print("\nFault code not found.")
            print("Please check the code and manufacturer.")

        connection.close()

    except sqlite3.Error as error:
        print("\nDatabase error:", error)

# ==========================================
# SYMPTOM-BASED FAULT PREDICTION
# ==========================================

def symptom_prediction():

    user_input = input(
        "\nEnter your car symptoms: "
    ).strip()

    if not user_input:
        print("\nPlease enter car symptoms.")
        return

    user_vector = vectorizer.transform([user_input])

    similarities = cosine_similarity(
        user_vector,
        feature_matrix
    )[0]

    max_score = similarities.max()

    # Reject unrelated symptoms
    if max_score < 0.40:

        print("\nNo relevant car fault found.")
        print("Please enter different car symptoms.")
        return

    # Find top 3 possible matches
    top_matches = similarities.argsort()[::-1][:3]

    print("\n===== POSSIBLE FAULTS =====")

    for index in top_matches:

        print("\nCategory:", data.iloc[index]["category"])

        print(
            "Possible Fault:",
            data.iloc[index]["subcategory"]
        )

        print(
            "Matching Symptoms:",
            data.iloc[index]["symptoms"]
        )

        print(
            "Similarity Score:",
            round(similarities[index] * 100, 2),
            "%"
        )

        print("\nRecommended Diagnosis Steps:")

        diagnosis_steps = original_data[index].get(
            "diagnosis_steps",
            []
        )

        for step in diagnosis_steps:

            print("-", step["step"])

            print(
                "  Possible Results:",
                ", ".join(step.get("result", []))
            )

        print("-" * 40)

    print("\nPrediction completed!")

    print(
        "These are possible matches, not confirmed diagnoses."
    )

# ==========================================
# MAIN MENU
# ==========================================

print("===== BREAKDOWN CAR ASSISTANT =====")

print("1. Symptom-Based Fault Prediction")
print("2. OBD-II Fault Code Identification")

choice = input("\nChoose an option (1 or 2): ").strip()

if choice == "1":

    symptom_prediction()

elif choice == "2":

    obd_lookup()

else:

    print("\nInvalid choice. Please select 1 or 2.")