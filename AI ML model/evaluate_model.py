
from aiml_module import predict_symptoms

# Test cases selected from the actual dataset
test_cases = [
    {
        "symptoms": "ABS warning light on, Brake pedal pulsation",
        "expected": "ABS Control Module"
    },
    {
        "symptoms": "No cold air from vents, Loud noise when AC is on",
        "expected": "AC Compressor"
    },
    {
        "symptoms": "Engine cranks slowly, Clicking sound when starting",
        "expected": "Battery Replacement"
    },
    {
        "symptoms": "Rotten egg smell from exhaust, Check engine light on",
        "expected": "Catalytic Converter"
    },
    {
        "symptoms": "Blue smoke from exhaust, Loss of engine power",
        "expected": "Piston Rings"
    },
    {
        "symptoms": "Engine overheating, Coolant leak",
        "expected": "Radiator"
    }
]

passed = 0
total = len(test_cases)

print("\n===== AI/ML MODEL EVALUATION =====")

for i, test in enumerate(test_cases, 1):

    result = predict_symptoms(test["symptoms"])

    print(f"\nTest {i}")
    print("Input:", test["symptoms"])
    print("Expected:", test["expected"])

    if result["success"]:
        predictions = [
            match["possible_fault"]
            for match in result["matches"]
        ]

        print("Top 3 predictions:", predictions)

        if any(
            test["expected"].lower() in fault.lower()
            for fault in predictions
        ):
            print("Result: PASS")
            passed += 1
        else:
            print("Result: FAIL")
    else:
        print("No matching fault found.")
        print("Result: FAIL")

print("\n===== EVALUATION SUMMARY =====")
print("Total test cases:", total)
print("Correct matches in top 3:", passed)
print("Not found in top 3:", total - passed)

print("\nTop-3 hit rate:",
      round((passed / total) * 100, 2), "%")

print("\nNote: This is a small manual evaluation,")
print("not a validated measure of real-world accuracy.")

# Unknown input test
print("\n===== UNKNOWN INPUT TEST =====")

unknown = predict_symptoms(
    "I want to listen to music on my phone"
)

if unknown["success"]:
    print("Unrelated input returned a match.")
else:
    print("Unrelated input rejected successfully.")
