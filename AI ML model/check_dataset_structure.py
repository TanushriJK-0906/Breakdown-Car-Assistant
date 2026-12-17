
import json

file_name = "automotive_faults (AIML fault prediction).json"

with open(file_name, "r", encoding="utf-8") as file:
    data = json.load(file)

print("===== DATASET STRUCTURE =====")

print("\nAvailable fields:")
for key in data[0].keys():
    print("-", key)

print("\nChecking all records:")
for i, item in enumerate(data[:5], start=1):
    print(f"\nRecord {i}")
    print("Category:", item.get("category"))
    print("Subcategory:", item.get("subcategory"))
    print("Symptoms:", item.get("symptoms"))
    print("Diagnosis steps:", item.get("diagnosis_steps"))

print("\nStructure checking completed!")
