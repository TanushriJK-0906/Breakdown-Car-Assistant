
import json
from collections import Counter

# Load the dataset
file_name = "automotive_faults (AIML fault prediction).json"

with open(file_name, "r", encoding="utf-8") as file:
    data = json.load(file)

print("===== CAR FAULT DATASET ANALYSIS =====")

# Total records
print("\nTotal fault records:", len(data))

# Categories
categories = Counter(item["category"] for item in data)

print("\nFault Categories:")
for category, count in categories.items():
    print(category, ":", count)

# Display first record
print("\nSample Fault Record:")
print(json.dumps(data[0], indent=4))

# Display all symptoms
print("\nSymptoms in first record:")
for symptom in data[0].get("symptoms", []):
    print("-", symptom)

print("\nDataset inspection completed!")
